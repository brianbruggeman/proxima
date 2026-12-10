//! Operands that carry a `view` (a `keepdims` mean's unit axes, an
//! `Unsqueeze`'s inserted axes) read by `Pow`, `Sub` and `Relu` lowered
//! through [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU
//! backend. Expectations are hand-derived literals; each case has a control
//! that alters the expected value and must fail.

use std::error::Error;

use proxima_onnx::lower::{Lowered, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorProto,
    TensorShapeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::{ConstantLiteral, Op};

#[macro_use]
#[path = "support/compare.rs"]
mod compare;
type TestResult = Result<(), Box<dyn Error>>;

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

fn ints_attribute(name: &'static str, values: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        ints: values.to_vec(),
        ..AttributeProto::default()
    }
}

fn scalar_constant(output: &'static str, value: ConstantLiteral) -> NodeProto<'static> {
    let attribute = AttributeProto {
        name: "value",
        t: Some(float_tensor("", &[], &[value])),
        ..AttributeProto::default()
    };
    node("Constant", &[], output, vec![attribute])
}

fn mean_over(input: &'static str, output: &'static str, axes: &[i64]) -> NodeProto<'static> {
    node(
        "ReduceMean",
        &[input],
        output,
        vec![ints_attribute("axes", axes)],
    )
}

fn run(
    nodes: Vec<NodeProto<'static>>,
    initializer: Vec<TensorProto<'static>>,
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), Box<dyn Error>> {
    let graph = GraphProto {
        node: nodes,
        name: "viewed_operands",
        initializer,
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    evaluate(&lowered)
}

fn evaluate(lowered: &Lowered) -> Result<(Vec<ConstantLiteral>, Vec<u64>), Box<dyn Error>> {
    evaluate_with(lowered, &[])
}

fn evaluate_with(
    lowered: &Lowered,
    feeds: &[(&str, &[ConstantLiteral])],
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), Box<dyn Error>> {
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .chain(feeds.iter().copied())
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])?;
    let (data, _) = evaluated.get(output).ok_or("the graph output is absent")?;
    let (_, shape) = lowered
        .graph_output_shapes
        .first()
        .ok_or("the graph output has no logical shape")?;
    Ok((data.to_vec(), shape.clone()))
}

fn columns() -> TensorProto<'static> {
    float_tensor("x", &[2, 3], &[1.0, 2.0, 3.0, 3.0, 6.0, 9.0])
}

#[test]
fn pow_of_a_keepdims_mean_squares_the_means() -> TestResult {
    let nodes = vec![
        scalar_constant("e", 2.0),
        mean_over("x", "m", &[0]),
        node("Pow", &["m", "e"], "y", vec![]),
    ];

    let actual = run(nodes, vec![columns()])?;

    assert_close!("viewed", actual, [4.0, 16.0, 36.0], &[1, 3]);
    Ok(())
}

#[test]
fn sub_of_two_keepdims_means_subtracts_columnwise() -> TestResult {
    let nodes = vec![
        scalar_constant("e", 2.0),
        node("Pow", &["x", "e"], "xs", vec![]),
        mean_over("xs", "exs", &[0]),
        mean_over("x", "m", &[0]),
        node("Sub", &["exs", "m"], "y", vec![]),
    ];

    let actual = run(nodes, vec![columns()])?;

    assert_close!("viewed", actual, [3.0, 16.0, 39.0], &[1, 3]);
    Ok(())
}

#[test]
fn variance_chain_matches_hand_computed_columns() -> TestResult {
    let nodes = vec![
        scalar_constant("e", 2.0),
        mean_over("x", "m", &[0]),
        node("Pow", &["x", "e"], "xs", vec![]),
        mean_over("xs", "exs", &[0]),
        node("Pow", &["m", "e"], "ms", vec![]),
        node("Sub", &["exs", "ms"], "y", vec![]),
    ];

    let actual = run(nodes, vec![columns()])?;

    assert_close!("viewed", actual, [1.0, 4.0, 9.0], &[1, 3]);
    Ok(())
}

#[test]
fn relu_of_a_keepdims_mean_clamps_the_means() -> TestResult {
    let signed = float_tensor("x", &[2, 3], &[1.0, -2.0, 3.0, 3.0, -6.0, 9.0]);
    let nodes = vec![mean_over("x", "m", &[0]), node("Relu", &["m"], "y", vec![])];

    let actual = run(nodes, vec![signed])?;

    assert_close!("viewed", actual, [2.0, 0.0, 6.0], &[1, 3]);
    Ok(())
}

#[test]
fn sub_of_keepdims_means_over_different_axes_keeps_both_views() -> TestResult {
    let cube: Vec<ConstantLiteral> = (0..24)
        .map(|index| (100 * (index / 12) + 10 * ((index / 4) % 3) + index % 4) as ConstantLiteral)
        .collect();
    let nodes = vec![
        mean_over("x", "by_n", &[0]),
        mean_over("x", "by_nc", &[0, 1]),
        node("Sub", &["by_n", "by_nc"], "y", vec![]),
    ];

    let actual = run(nodes, vec![float_tensor("x", &[2, 3, 4], &cube)])?;

    let mut expected = vec![-10.0; 4];
    expected.extend([0.0; 4]);
    expected.extend([10.0; 4]);
    assert_close!("viewed", actual, expected, &[1, 3, 4]);
    Ok(())
}

fn constant_channel_means() -> Vec<ConstantLiteral> {
    let bases: [ConstantLiteral; 3] = [0.5, 1.0, 2.0];
    let scales: [ConstantLiteral; 3] = [1.0, 2.0, 3.0];
    (0..27)
        .map(|index| {
            let channel = (index / 3) % 3;
            let row = (index % 3) as ConstantLiteral;
            bases[channel] + (row - 1.0) * scales[channel]
        })
        .collect()
}

#[test]
fn expanded_mean_variance_normalization_standardizes_each_channel() -> TestResult {
    let nodes = vec![
        scalar_constant("exponent", 2.0),
        scalar_constant("epsilon", 1e-9),
        mean_over("x", "x_rm", &[0, 2, 3]),
        node("Pow", &["x_rm", "exponent"], "ex_squared", vec![]),
        node("Pow", &["x", "exponent"], "x_squared", vec![]),
        mean_over("x_squared", "e_xsquared", &[0, 2, 3]),
        node("Sub", &["e_xsquared", "ex_squared"], "variance", vec![]),
        node("Sqrt", &["variance"], "std", vec![]),
        node("Sub", &["x", "x_rm"], "x_variance", vec![]),
        node("Add", &["std", "epsilon"], "processed_std", vec![]),
        node("Div", &["x_variance", "processed_std"], "y", vec![]),
    ];
    let image = float_tensor("x", &[3, 3, 3, 1], &constant_channel_means());

    let actual = run(nodes, vec![image])?;

    let unit: ConstantLiteral = 1.224_744_9;
    let expected: Vec<ConstantLiteral> = (0..27)
        .map(|index| ((index % 3) as ConstantLiteral - 1.0) * unit)
        .collect();
    assert_close!("viewed", actual, expected, &[3, 3, 3, 1]);
    Ok(())
}

fn int_attribute(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn mean_then(
    op_type: &'static str,
    inputs: &[&'static str],
    attribute: Vec<AttributeProto<'static>>,
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), Box<dyn Error>> {
    let nodes = vec![
        mean_over("x", "m", &[0]),
        node(op_type, inputs, "y", attribute),
    ];
    run(nodes, vec![columns()])
}

#[test]
fn tanh_of_a_keepdims_mean_reads_through_the_view() -> TestResult {
    let actual = mean_then("Tanh", &["m"], vec![])?;
    assert_close!(
        "viewed",
        actual,
        &[0.964_027_6, 0.999_329_3, 0.999_987_7],
        &[1, 3]
    );
    Ok(())
}

#[test]
fn sigmoid_of_a_keepdims_mean_squashes_the_means() -> TestResult {
    let actual = mean_then("Sigmoid", &["m"], vec![])?;
    assert_close!(
        "viewed",
        actual,
        &[0.880_797_1, 0.982_013_8, 0.997_527_4],
        &[1, 3]
    );
    Ok(())
}

#[test]
fn reduce_sum_of_a_keepdims_mean_adds_the_means() -> TestResult {
    let actual = mean_then("ReduceSum", &["m"], vec![ints_attribute("axes", &[1])])?;
    assert_close!("viewed", actual, [12.0], &[1, 1]);
    Ok(())
}

#[test]
fn reduce_mean_of_a_keepdims_mean_averages_the_means() -> TestResult {
    let actual = mean_then("ReduceMean", &["m"], vec![ints_attribute("axes", &[1])])?;
    assert_close!("viewed", actual, [4.0], &[1, 1]);
    Ok(())
}

#[test]
fn softmax_of_a_keepdims_mean_normalizes_the_means() -> TestResult {
    let actual = mean_then("Softmax", &["m"], vec![int_attribute("axis", 1)])?;
    assert_close!(
        "viewed",
        actual,
        &[0.015_876_24, 0.117_310_43, 0.866_813_3],
        &[1, 3]
    );
    Ok(())
}

#[test]
fn log_softmax_of_a_keepdims_mean_normalizes_the_means() -> TestResult {
    let actual = mean_then("LogSoftmax", &["m"], vec![int_attribute("axis", 1)])?;
    assert_close!(
        "viewed",
        actual,
        &[-4.142_93, -2.142_93, -0.142_93],
        &[1, 3]
    );
    Ok(())
}

#[test]
fn transpose_of_a_keepdims_mean_swaps_its_axes() -> TestResult {
    let actual = mean_then("Transpose", &["m"], vec![ints_attribute("perm", &[1, 0])])?;
    assert_close!("viewed", actual, [2.0, 4.0, 6.0], &[3, 1]);
    Ok(())
}

#[test]
fn concat_of_two_keepdims_means_joins_them() -> TestResult {
    let actual = mean_then("Concat", &["m", "m"], vec![int_attribute("axis", 1)])?;
    assert_close!("viewed", actual, [2.0, 4.0, 6.0, 2.0, 4.0, 6.0], &[1, 6]);
    Ok(())
}

fn int64_tensor(name: &'static str, values: &[i64]) -> TensorProto<'static> {
    TensorProto {
        dims: vec![values.len() as i64],
        data_type: 7,
        int64_data: values.to_vec(),
        name,
        ..TensorProto::default()
    }
}

fn unsqueeze(input: &'static str, output: &'static str, axes: &[i64]) -> NodeProto<'static> {
    node(
        "Unsqueeze",
        &[input],
        output,
        vec![ints_attribute("axes", axes)],
    )
}

#[test]
fn where_of_a_viewed_condition_and_a_viewed_branch_selects_per_cell() -> TestResult {
    let nodes = vec![
        scalar_constant("three", 3.0),
        scalar_constant("zero", 0.0),
        mean_over("x", "m", &[0]),
        node("Greater", &["m", "three"], "c", vec![]),
        mean_over("x", "r", &[1]),
        node("Where", &["c", "r", "zero"], "y", vec![]),
    ];

    let actual = run(nodes, vec![columns()])?;

    assert_close!("viewed", actual, [0.0, 2.0, 2.0, 0.0, 6.0, 6.0], &[2, 3]);
    Ok(())
}

#[test]
fn batch_normalization_of_an_unsqueezed_input_normalizes_each_channel() -> TestResult {
    let image = float_tensor("x", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let parameters = vec![
        float_tensor("scale", &[3], &[1.0, 1.0, 1.0]),
        float_tensor("bias", &[3], &[0.0, 0.0, 0.0]),
        float_tensor("mean", &[3], &[2.5, 3.5, 4.5]),
        float_tensor("var", &[3], &[2.25, 2.25, 2.25]),
    ];
    let nodes = vec![
        unsqueeze("x", "u", &[2]),
        node(
            "BatchNormalization",
            &["u", "scale", "bias", "mean", "var"],
            "y",
            vec![],
        ),
    ];

    let actual = run(nodes, [vec![image], parameters].concat())?;

    assert_close!(
        "viewed",
        actual,
        &[-1.0, -1.0, -1.0, 1.0, 1.0, 1.0],
        &[2, 3, 1]
    );
    Ok(())
}

#[test]
fn gather_of_an_unsqueezed_table_reads_the_viewed_data() -> TestResult {
    let nodes = vec![
        unsqueeze("x", "u", &[0]),
        node("Gather", &["u", "idx"], "y", vec![int_attribute("axis", 1)]),
    ];

    let actual = run(nodes, vec![columns(), int64_tensor("idx", &[1, 0])])?;

    assert_close!(
        "viewed",
        actual,
        &[3.0, 6.0, 9.0, 1.0, 2.0, 3.0],
        &[1, 2, 3]
    );
    Ok(())
}

#[test]
fn slice_of_a_keepdims_mean_keeps_the_sliced_columns() -> TestResult {
    let nodes = vec![
        mean_over("x", "m", &[0]),
        node("Slice", &["m", "starts", "ends", "axes"], "y", vec![]),
    ];
    let bounds = vec![
        int64_tensor("starts", &[1]),
        int64_tensor("ends", &[3]),
        int64_tensor("axes", &[1]),
    ];

    let actual = run(nodes, [vec![columns()], bounds].concat())?;

    assert_close!("viewed", actual, [4.0, 6.0], &[1, 2]);
    Ok(())
}

fn graph_input(name: &'static str, dims: &[i64], elem_type: i32) -> ValueInfoProto<'static> {
    let dim = |extent: &i64| Dimension {
        value: Some(DimensionValue::Value(*extent)),
        ..Dimension::default()
    };
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type,
                shape: Some(TensorShapeProto {
                    dim: dims.iter().map(dim).collect(),
                }),
            })),
            ..TypeProto::default()
        }),
        ..ValueInfoProto::default()
    }
}

#[test]
fn gather_of_unsqueezed_indices_reads_the_viewed_indices() -> TestResult {
    let nodes = vec![
        unsqueeze("idx", "u", &[0]),
        node("Gather", &["x", "u"], "y", vec![int_attribute("axis", 0)]),
    ];
    let graph = GraphProto {
        node: nodes,
        name: "viewed_indices",
        initializer: vec![columns()],
        input: vec![graph_input("idx", &[2], 7)],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let feeds: Vec<(&str, &[ConstantLiteral])> = vec![("idx", &[1.0, 0.0])];

    let actual = evaluate_with(&lowered, &feeds)?;

    assert_close!("viewed", actual, [3.0, 6.0, 9.0, 1.0, 2.0, 3.0], &[1, 2, 3]);
    Ok(())
}

#[test]
fn relu_of_a_reshape_that_drops_a_real_unit_axis() -> TestResult {
    let row = float_tensor("x", &[1, 3], &[1.0, -2.0, 3.0]);
    let nodes = vec![
        unsqueeze("x", "u", &[0]),
        node("Reshape", &["u", "target"], "r", vec![]),
        node("Relu", &["r"], "y", vec![]),
    ];

    let actual = run(nodes, vec![row, int64_tensor("target", &[3])])?;

    assert_close!("viewed", actual, [1.0, 0.0, 3.0], &[3]);
    Ok(())
}

fn flatten_contraction_parameters() -> Vec<TensorProto<'static>> {
    let cube = [1.0, -2.0, 3.0, -4.0, 5.0, 6.0, -7.0, 8.0];
    vec![
        float_tensor("x", &[2, 2, 2], &cube),
        float_tensor("b", &[4, 2], &[1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0]),
    ]
}

/// Rows [1,0,3,0] and [5,6,0,8] against columns [1,1,1,1] and [1,2,3,4]:
/// 4, 1+9=10 and 19, 5+12+32=49.
#[test]
fn relu_of_a_flatten_feeds_a_contraction_through_the_merged_read() -> TestResult {
    let nodes = vec![
        node("Flatten", &["x"], "f", vec![int_attribute("axis", 1)]),
        node("Relu", &["f"], "r", vec![]),
        node("Gemm", &["r", "b"], "y", vec![]),
    ];

    let actual = run(nodes, flatten_contraction_parameters())?;

    assert_close!("viewed", actual, [4.0, 10.0, 19.0, 49.0], &[2, 2]);
    Ok(())
}

/// A flatten plus a [1,1,1,1] bias is rows [2,-1,4,-3] and [6,7,-6,9]:
/// 2, 2-2+12-12=0 and 16, 6+14-18+36=38.
#[test]
fn flatten_plus_a_bias_feeds_a_contraction_through_the_merged_read() -> TestResult {
    let mut parameters = flatten_contraction_parameters();
    parameters.push(float_tensor("bias", &[4], &[1.0; 4]));
    let nodes = vec![
        node("Flatten", &["x"], "f", vec![int_attribute("axis", 1)]),
        node("Add", &["f", "bias"], "r", vec![]),
        node("Gemm", &["r", "b"], "y", vec![]),
    ];

    let actual = run(nodes, parameters)?;

    assert_close!("viewed", actual, [2.0, 0.0, 16.0, 38.0], &[2, 2]);
    Ok(())
}

/// The flatten's transpose is [[1,5],[-2,6],[3,-7],[-4,8]]; a row of ones
/// sums its columns: 1-2+3-4=-2 and 5+6-7+8=12.
#[test]
fn transpose_of_a_flatten_feeds_a_contraction_through_the_merged_read() -> TestResult {
    let mut parameters = flatten_contraction_parameters();
    parameters.push(float_tensor("ones", &[1, 4], &[1.0; 4]));
    let nodes = vec![
        node("Flatten", &["x"], "f", vec![int_attribute("axis", 1)]),
        node(
            "Transpose",
            &["f"],
            "t",
            vec![ints_attribute("perm", &[1, 0])],
        ),
        node("Gemm", &["ones", "t"], "y", vec![]),
    ];

    let actual = run(nodes, parameters)?;

    assert_close!("viewed", actual, [-2.0, 12.0], &[1, 2]);
    Ok(())
}

/// Unsqueeze([0]) of columns() is [1,2,3]; a column of ones sums each row:
/// 1+2+3=6 and 3+6+9=18.
#[test]
fn product_of_an_unsqueezed_input_sums_each_row() -> TestResult {
    let ones = float_tensor("w", &[3, 1], &[1.0, 1.0, 1.0]);
    let nodes = vec![
        unsqueeze("x", "u", &[0]),
        node("MatMul", &["u", "w"], "y", vec![]),
    ];

    let actual = run(nodes, vec![columns(), ones])?;

    assert_close!("viewed", actual, [6.0, 18.0], &[1, 2, 1]);
    Ok(())
}

/// ReduceMean over axis 0 keeps a [1,3] view of [2,4,6]; ones [3,1] sum it
/// to 12 and a bias of 1 makes 13.
#[test]
fn dense_layer_of_a_keepdims_mean_sums_the_means_plus_bias() -> TestResult {
    let parameters = vec![
        columns(),
        float_tensor("w", &[3, 1], &[1.0, 1.0, 1.0]),
        float_tensor("c", &[1], &[1.0]),
    ];
    let nodes = vec![
        mean_over("x", "m", &[0]),
        node("Gemm", &["m", "w", "c"], "y", vec![]),
    ];

    let actual = run(nodes, parameters)?;

    assert_close!("viewed", actual, [13.0], &[1, 1]);
    Ok(())
}

/// Unsqueeze([0,1]) of columns() is [1,1,2,3]; a 1x1 kernel of 2 doubles it:
/// [2,4,6,6,12,18].
#[test]
fn convolution_of_an_unsqueezed_input_scales_each_cell() -> TestResult {
    let parameters = vec![columns(), float_tensor("k", &[1, 1, 1, 1], &[2.0])];
    let nodes = vec![
        unsqueeze("x", "u", &[0, 1]),
        node("Conv", &["u", "k"], "y", vec![]),
    ];

    let actual = run(nodes, parameters)?;

    assert_close!(
        "viewed",
        actual,
        &[2.0, 4.0, 6.0, 6.0, 12.0, 18.0],
        &[1, 1, 2, 3]
    );
    Ok(())
}

/// A 1x2 window over [[1,2,3],[3,6,9]] keeps the larger of each pair:
/// max(1,2)=2, max(2,3)=3, max(3,6)=6, max(6,9)=9.
#[test]
fn max_pool_of_an_unsqueezed_input_takes_each_window_maximum() -> TestResult {
    let nodes = vec![
        unsqueeze("x", "u", &[0, 1]),
        node(
            "MaxPool",
            &["u"],
            "y",
            vec![ints_attribute("kernel_shape", &[1, 2])],
        ),
    ];

    let actual = run(nodes, vec![columns()])?;

    assert_close!("viewed", actual, [2.0, 3.0, 6.0, 9.0], &[1, 1, 2, 2]);
    Ok(())
}

/// The column means are [2,4,6]; their sum with themselves is [4,8,12].
#[test]
fn sum_of_two_keepdims_means_adds_columnwise() -> TestResult {
    let nodes = vec![
        mean_over("x", "m", &[0]),
        node("Sum", &["m", "m"], "y", vec![]),
    ];

    let actual = run(nodes, vec![columns()])?;

    assert_close!("viewed", actual, [4.0, 8.0, 12.0], &[1, 3]);
    Ok(())
}

/// The cube's means over axis 0 are 50 + 10 * c + j (shape [3, 4]); over
/// axes 0 and 1 they are 60 + j (shape [4]). Their broadcast maximum is
/// 60 + j for c = 0 and 1, and 70 + j for c = 2.
#[test]
fn max_of_two_keepdims_means_takes_the_larger_per_cell() -> TestResult {
    let cube: Vec<ConstantLiteral> = (0..24)
        .map(|index| (100 * (index / 12) + 10 * ((index / 4) % 3) + index % 4) as ConstantLiteral)
        .collect();
    let nodes = vec![
        mean_over("x", "by_n", &[0]),
        mean_over("x", "by_nc", &[0, 1]),
        node("Max", &["by_n", "by_nc"], "y", vec![]),
    ];

    let actual = run(nodes, vec![float_tensor("x", &[2, 3, 4], &cube)])?;

    let mut expected = vec![60.0, 61.0, 62.0, 63.0];
    expected.extend([60.0, 61.0, 62.0, 63.0]);
    expected.extend([70.0, 71.0, 72.0, 73.0]);
    assert_close!("viewed", actual, expected, &[1, 3, 4]);
    Ok(())
}

fn signed_columns() -> TensorProto<'static> {
    float_tensor("x", &[2, 3], &[1.0, -2.0, 3.0, 3.0, -6.0, 9.0])
}

/// The column means are [2, -4, 6]; a slope of 0.5 halves the negative one.
#[test]
fn prelu_of_a_keepdims_mean_scales_only_the_negative_mean() -> TestResult {
    let slope = float_tensor("s", &[1], &[0.5]);
    let nodes = vec![
        mean_over("x", "m", &[0]),
        node("PRelu", &["m", "s"], "y", vec![]),
    ];

    let actual = run(nodes, vec![signed_columns(), slope])?;

    assert_close!("viewed", actual, [2.0, -2.0, 6.0], &[1, 3]);
    Ok(())
}

/// Celu with alpha 1 keeps 2 and 6 and maps -4 to exp(-4) - 1.
#[test]
fn celu_of_a_keepdims_mean_saturates_the_negative_mean() -> TestResult {
    let nodes = vec![mean_over("x", "m", &[0]), node("Celu", &["m"], "y", vec![])];

    let actual = run(nodes, vec![signed_columns()])?;

    assert_close!("viewed", actual, [2.0, -0.981_684_4, 6.0], &[1, 3]);
    Ok(())
}

/// The cube's means over axis 0 are 50 + 10 * c + j and over axes 0 and 1
/// 60 + j; their mean is 55 + 5 * c + j (shape [3, 4]).
#[test]
fn mean_of_two_keepdims_means_averages_them_per_cell() -> TestResult {
    let cube: Vec<ConstantLiteral> = (0..24)
        .map(|index| (100 * (index / 12) + 10 * ((index / 4) % 3) + index % 4) as ConstantLiteral)
        .collect();
    let nodes = vec![
        mean_over("x", "by_n", &[0]),
        mean_over("x", "by_nc", &[0, 1]),
        node("Mean", &["by_n", "by_nc"], "y", vec![]),
    ];

    let actual = run(nodes, vec![float_tensor("x", &[2, 3, 4], &cube)])?;

    let expected: Vec<ConstantLiteral> = (0..12)
        .map(|index| (55 + 5 * (index / 4) + index % 4) as ConstantLiteral)
        .collect();
    assert_close!("viewed", actual, expected, &[1, 3, 4]);
    Ok(())
}

/// A flatten of the cube is rows [1,-2,3,-4] and [5,6,-7,8]; the mean with
/// a [1,2,3,4] bias is [1,0,3,0] and [3,4,-2,6]. The output is the
/// flatten's logical shape, [2,4].
#[test]
fn mean_of_a_flatten_and_a_bias_averages_each_cell() -> TestResult {
    let mut parameters = flatten_contraction_parameters();
    parameters.push(float_tensor("bias", &[4], &[1.0, 2.0, 3.0, 4.0]));
    let nodes = vec![
        node("Flatten", &["x"], "f", vec![int_attribute("axis", 1)]),
        node("Mean", &["f", "bias"], "y", vec![]),
    ];

    let actual = run(nodes, parameters)?;

    assert_close!(
        "viewed",
        actual,
        [1.0, 0.0, 3.0, 0.0, 3.0, 4.0, -2.0, 6.0],
        &[2, 4]
    );
    Ok(())
}

/// Unsqueeze([0]) of columns() is [1,2,3]; a [1,2,1] kernel of (1, 10)
/// weighs the two rows: 1+30, 2+60 and 3+90.
#[test]
fn convolution_1d_of_an_unsqueezed_input_weighs_each_channel() -> TestResult {
    let parameters = vec![columns(), float_tensor("k", &[1, 2, 1], &[1.0, 10.0])];
    let nodes = vec![
        unsqueeze("x", "u", &[0]),
        node("Conv", &["u", "k"], "y", vec![]),
    ];

    let actual = run(nodes, parameters)?;

    assert_close!("viewed", actual, [31.0, 62.0, 93.0], &[1, 1, 3]);
    Ok(())
}

/// The column means of columns() are [2,4,6], kept as a [1,3] view; the L2
/// norm over axis 1 is sqrt(4 + 16 + 36). The output keeps
/// the shape [1] (keepdims 0).
#[test]
fn reduce_l2_of_a_keepdims_mean_takes_the_norm_of_the_means() -> TestResult {
    let nodes = vec![
        mean_over("x", "m", &[0]),
        node(
            "ReduceL2",
            &["m"],
            "y",
            vec![ints_attribute("axes", &[1]), int_attribute("keepdims", 0)],
        ),
    ];

    let actual = run(nodes, vec![columns()])?;

    assert_close!("viewed", actual, [7.483_315], &[1]);
    Ok(())
}

/// Unsqueeze([0]) of columns() is [1,2,3]; each row standardizes to
/// (x - mean) / sqrt(variance + 1e-5) with a unit scale: row [1,2,3] has
/// variance 2/3, row [3,6,9] has variance 6.
#[test]
fn layer_normalization_of_an_unsqueezed_input_standardizes_each_row() -> TestResult {
    let nodes = vec![
        unsqueeze("x", "u", &[0]),
        node("LayerNormalization", &["u", "g"], "y", vec![]),
    ];
    let parameters = vec![columns(), float_tensor("g", &[3], &[1.0, 1.0, 1.0])];

    let actual = run(nodes, parameters)?;

    assert_close!(
        "viewed",
        actual,
        [
            -1.224_735_7,
            0.0,
            1.224_735_7,
            -1.224_743_9,
            0.0,
            1.224_743_9
        ],
        &[1, 2, 3]
    );
    Ok(())
}

fn viewed_bias() -> Vec<NodeProto<'static>> {
    vec![mean_over("b", "bias", &[0])]
}

/// The bias is the mean of [1,2,3] kept as a [1] view over a rank-0 node: 2.
/// Unsqueeze([0]) of columns() weighed by a [1,2,1] kernel of (1, 10) is
/// [31,62,93], and the bias adds 2 to each.
#[test]
fn convolution_1d_with_a_viewed_bias_adds_the_bias() -> TestResult {
    let parameters = vec![
        columns(),
        float_tensor("k", &[1, 2, 1], &[1.0, 10.0]),
        float_tensor("b", &[3], &[1.0, 2.0, 3.0]),
    ];
    let mut nodes = viewed_bias();
    nodes.push(unsqueeze("x", "u", &[0]));
    nodes.push(node("Conv", &["u", "k", "bias"], "y", vec![]));

    let actual = run(nodes, parameters)?;

    assert_close!("viewed", actual, [33.0, 64.0, 95.0], &[1, 1, 3]);
    Ok(())
}

/// A [1,1,1,1,2] volume of (1, 2) scaled by a 1x1x1 kernel of 2 is (2, 4);
/// the viewed bias of 2 makes (4, 6).
#[test]
fn convolution_3d_with_a_viewed_bias_adds_the_bias() -> TestResult {
    let parameters = vec![
        float_tensor("x", &[1, 1, 1, 1, 2], &[1.0, 2.0]),
        float_tensor("k", &[1, 1, 1, 1, 1], &[2.0]),
        float_tensor("b", &[3], &[1.0, 2.0, 3.0]),
    ];
    let mut nodes = viewed_bias();
    nodes.push(node("Conv", &["x", "k", "bias"], "y", vec![]));

    let actual = run(nodes, parameters)?;

    assert_close!("viewed", actual, [4.0, 6.0], &[1, 1, 1, 1, 2]);
    Ok(())
}

/// A 1x1 kernel of 2 doubles columns() ([1,1,2,3] after Unsqueeze) and the
/// viewed bias of 2 is added: [4,6,8,8,14,20].
#[test]
fn convolution_2d_with_a_viewed_bias_adds_the_bias() -> TestResult {
    let parameters = vec![
        columns(),
        float_tensor("k", &[1, 1, 1, 1], &[2.0]),
        float_tensor("b", &[3], &[1.0, 2.0, 3.0]),
    ];
    let mut nodes = viewed_bias();
    nodes.push(unsqueeze("x", "u", &[0, 1]));
    nodes.push(node("Conv", &["u", "k", "bias"], "y", vec![]));

    let actual = run(nodes, parameters)?;

    assert_close!(
        "viewed",
        actual,
        [4.0, 6.0, 8.0, 8.0, 14.0, 20.0],
        &[1, 1, 2, 3]
    );
    Ok(())
}

/// Pow(x, 0) is a tensor of ones whatever x holds, and it keeps x's dtype: an
/// int64 initializer lowers to the INT32 the lowering gives that element type,
/// not the FLOAT32 a bare scalar one would carry.
#[test]
fn pow_with_exponent_zero_keeps_the_integer_dtype_of_its_base() -> TestResult {
    let graph = GraphProto {
        node: vec![
            scalar_constant("e", 0.0),
            node("Pow", &["x", "e"], "y", vec![]),
        ],
        name: "pow_zero_dtype",
        initializer: vec![int64_tensor("x", &[1, 2, 3])],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };

    let lowered = lower_graph(&graph)?;

    let output = lowered.graph_outputs[0].1;
    let input = lowered
        .program
        .iter()
        .find(|op| matches!(op, Op::Input { .. }))
        .map(Op::dtype);
    let exponent = lowered
        .program
        .iter()
        .find(|op| matches!(op, Op::Constant { .. }))
        .map(Op::dtype);
    assert_ne!(
        input, exponent,
        "the exponent must not share the base's dtype"
    );
    assert_eq!(Some(lowered.program[output.0 as usize].dtype()), input);
    Ok(())
}

/// The identity perm leaves the flatten's rows [1,-2,3,-4] and [5,6,-7,8]
/// as they are, so the gemm sums them against [1,1,1,1] and [1,2,3,4]:
/// -2, 1-4+9-16=-10 and 12, 5+12-21+32=28.
#[test]
fn identity_transpose_of_a_flatten_keeps_the_merged_read() -> TestResult {
    let nodes = vec![
        node("Flatten", &["x"], "f", vec![int_attribute("axis", 1)]),
        node(
            "Transpose",
            &["f"],
            "t",
            vec![ints_attribute("perm", &[0, 1])],
        ),
        node("Gemm", &["t", "b"], "y", vec![]),
    ];

    let actual = run(nodes, flatten_contraction_parameters())?;

    assert_close!("viewed", actual, [-2.0, -10.0, 12.0, 28.0], &[2, 2]);
    Ok(())
}

fn ramp(name: &'static str, dims: &[i64]) -> TensorProto<'static> {
    let count: i64 = dims.iter().product();
    let data: Vec<ConstantLiteral> = (1..=count).map(|value| value as ConstantLiteral).collect();
    float_tensor(name, dims, &data)
}

/// The reshape reads rows [1,2,3,4] and [5,6,7,8]; adding [10,20,30,40] and
/// [50,60,70,80] gives [11,22,33,44] and [55,66,77,88], and the column
/// [1,2,3,4] sums them: 11+44+99+176=330 and 55+132+231+352=770.
#[test]
fn add_on_a_rank_three_reshape_merged_value_reads_the_merged_axis() -> TestResult {
    let other = float_tensor(
        "other",
        &[1, 2, 4],
        &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
    );
    let nodes = vec![
        node("Reshape", &["x", "target"], "r", vec![]),
        node("Add", &["r", "other"], "s", vec![]),
        node("MatMul", &["s", "w"], "y", vec![]),
    ];
    let parameters = vec![
        ramp("x", &[1, 2, 2, 2]),
        int64_tensor("target", &[1, 2, 4]),
        other,
        ramp("w", &[4, 1]),
    ];

    let actual = run(nodes, parameters)?;

    assert_close!("viewed", actual, [330.0, 770.0], &[1, 2, 1]);
    Ok(())
}

/// Flatten at axis 2 of a [2,2,2,2] ramp is four rows [1..4], [5..8],
/// [9..12], [13..16]; the column [1,2,3,4] gives 30, 70, 110 and 150, and
/// the product is the ONNX shape [4,1].
#[test]
fn flatten_axis_two_of_rank_four_feeds_a_product_over_both_row_axes() -> TestResult {
    let nodes = vec![
        node("Flatten", &["x"], "f", vec![int_attribute("axis", 2)]),
        node("MatMul", &["f", "w"], "y", vec![]),
    ];
    let parameters = vec![ramp("x", &[2, 2, 2, 2]), ramp("w", &[4, 1])];

    let actual = run(nodes, parameters)?;

    assert_close!("viewed", actual, [30.0, 70.0, 110.0, 150.0], &[4, 1]);
    Ok(())
}

fn transpose_perm(input: &'static str, output: &'static str, perm: &[i64]) -> NodeProto<'static> {
    node(
        "Transpose",
        &[input],
        output,
        vec![ints_attribute("perm", perm)],
    )
}

/// The sce structure at small size: a [2,2,2,2,2] ramp merges its last three
/// axes to [2,2,8] and transposes to [2,8,2], whose entry [a][j][b] is
/// 16a+8b+j+1. The column [1,2] contracts b: 3j+19 for a=0 and 3j+67 for
/// a=1, one value per row of eight, in the ONNX shape [2,8,1].
#[test]
fn transpose_of_a_merge_under_a_kept_prefix_feeds_a_product() -> TestResult {
    let nodes = vec![
        node("Reshape", &["x", "target"], "r", vec![]),
        transpose_perm("r", "t", &[0, 2, 1]),
        node("MatMul", &["t", "w"], "y", vec![]),
    ];
    let parameters = vec![
        ramp("x", &[2, 2, 2, 2, 2]),
        int64_tensor("target", &[2, 2, 8]),
        ramp("w", &[2, 1]),
    ];

    let actual = run(nodes, parameters)?;

    let expected = [
        19.0, 22.0, 25.0, 28.0, 31.0, 34.0, 37.0, 40.0, 67.0, 70.0, 73.0, 76.0, 79.0, 82.0, 85.0,
        88.0,
    ];
    assert_close!("viewed", actual, expected, &[2, 8, 1]);
    Ok(())
}

/// A [2,2,2,3] ramp merges its last two axes to [2,2,6]; perm [2,0,1] reads
/// entry [c][a][b] as 12a+6b+c+1, listed by c then a then b, in the ONNX
/// shape [6,2,2].
#[test]
fn rank_three_perm_of_a_merged_value_moves_the_merged_group_first() -> TestResult {
    let nodes = vec![
        node("Reshape", &["x", "target"], "r", vec![]),
        transpose_perm("r", "y", &[2, 0, 1]),
    ];
    let parameters = vec![ramp("x", &[2, 2, 2, 3]), int64_tensor("target", &[2, 2, 6])];

    let actual = run(nodes, parameters)?;

    let expected = [
        1.0, 7.0, 13.0, 19.0, 2.0, 8.0, 14.0, 20.0, 3.0, 9.0, 15.0, 21.0, 4.0, 10.0, 16.0, 22.0,
        5.0, 11.0, 17.0, 23.0, 6.0, 12.0, 18.0, 24.0,
    ];
    assert_close!("viewed", actual, expected, &[6, 2, 2]);
    Ok(())
}

/// A [1,2,2,3] ramp merges its last two axes to [1,2,6]: channel 0 holds
/// 1..6 and channel 1 holds 7..12. A width-two unit kernel sums both
/// channels over each pair of neighbours: (l+1)+(l+2)+(l+7)+(l+8) = 4l+18,
/// giving 18, 22, 26, 30 and 34.
#[test]
fn conv_reads_an_image_merged_by_a_reshape() -> TestResult {
    let nodes = vec![
        node("Reshape", &["x", "target"], "r", vec![]),
        node("Conv", &["r", "w"], "y", vec![]),
    ];
    let parameters = vec![
        ramp("x", &[1, 2, 2, 3]),
        int64_tensor("target", &[1, 2, 6]),
        float_tensor("w", &[1, 2, 2], &[1.0; 4]),
    ];

    let actual = run(nodes, parameters)?;

    assert_close!("viewed", actual, [18.0, 22.0, 26.0, 30.0, 34.0], &[1, 1, 5]);
    Ok(())
}

/// Unit weights pass the image [1,2] through, and the bias [2,3] merged to
/// [6] adds 1..6 per output channel: channel o holds 1+o+1 and 2+o+1.
#[test]
fn conv_adds_a_bias_merged_by_a_reshape() -> TestResult {
    let nodes = vec![
        node("Reshape", &["grid", "target"], "bias", vec![]),
        node("Conv", &["x", "w", "bias"], "y", vec![]),
    ];
    let parameters = vec![
        float_tensor("x", &[1, 1, 2], &[1.0, 2.0]),
        float_tensor("w", &[6, 1, 1], &[1.0; 6]),
        ramp("grid", &[2, 3]),
        int64_tensor("target", &[6]),
    ];

    let actual = run(nodes, parameters)?;

    let expected = [2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0, 6.0, 6.0, 7.0, 7.0, 8.0];
    assert_close!("viewed", actual, expected, &[1, 6, 2]);
    Ok(())
}

/// Unsqueeze leaves [1,2,3] viewed over the [2,3] ramp; flattening it from
/// axis 1 merges two real axes, and the column [1..6] gives 1+4+9+16+25+36=91.
#[test]
fn flatten_of_a_viewed_value_merges_its_real_axes() -> TestResult {
    let nodes = vec![
        unsqueeze("x", "u", &[0]),
        node("Flatten", &["u"], "f", vec![int_attribute("axis", 1)]),
        node("Gemm", &["f", "w"], "y", vec![]),
    ];
    let parameters = vec![ramp("x", &[2, 3]), ramp("w", &[6, 1])];

    let actual = run(nodes, parameters)?;

    assert_close!("viewed", actual, [91.0], &[1, 1]);
    Ok(())
}

/// Flatten at axis 0 of the [2,3] ramp is the single row [1..6] of shape
/// [1,6], whose leading unit axis has no real axis behind it. Adding the
/// bias [10,20,30,40,50,60] and reshaping to [1,6] copies that merged value
/// out, giving [11,22,33,44,55,66].
#[test]
fn flatten_at_axis_zero_then_add_a_row_bias_copies_the_unit_leading_axis() -> TestResult {
    let nodes = vec![
        node("Flatten", &["x"], "f", vec![int_attribute("axis", 0)]),
        node("Add", &["f", "bias"], "s", vec![]),
        node("Reshape", &["s", "target"], "y", vec![]),
    ];
    let bias = float_tensor("bias", &[1, 6], &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
    let parameters = vec![ramp("x", &[2, 3]), bias, int64_tensor("target", &[1, 6])];

    let actual = run(nodes, parameters)?;

    assert_close!(
        "viewed",
        actual,
        [11.0, 22.0, 33.0, 44.0, 55.0, 66.0],
        &[1, 6]
    );
    Ok(())
}

/// Flatten at axis 1 of the [2,3,4] ramp merges its trailing axes into the
/// rows 1..12 and 13..24; the cast to float32 keeps every one of the 24 cells.
#[test]
fn cast_of_a_flatten_keeps_every_merged_cell() -> TestResult {
    let nodes = vec![
        node("Flatten", &["x"], "f", vec![int_attribute("axis", 1)]),
        node("Cast", &["f"], "c", vec![int_attribute("to", 1)]),
        node("Reshape", &["c", "target"], "y", vec![]),
    ];
    let parameters = vec![ramp("x", &[2, 3, 4]), int64_tensor("target", &[2, 12])];

    let actual = run(nodes, parameters)?;

    let expected: Vec<ConstantLiteral> = (1..=24).map(|value| value as ConstantLiteral).collect();
    assert_close!("viewed", actual, expected, &[2, 12]);
    Ok(())
}

/// The reshape merges [1,2,2,2] into the rows [1,-2,3,-4] and [5,-6,7,-8];
/// the unsqueezed leading axis keeps them, and the relu zeroes each negative.
#[test]
fn relu_of_an_unsqueezed_reshape_merge_keeps_every_cell() -> TestResult {
    let signed = float_tensor(
        "x",
        &[1, 2, 2, 2],
        &[1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0],
    );
    let nodes = vec![
        node("Reshape", &["x", "target"], "r", vec![]),
        unsqueeze("r", "u", &[0]),
        node("Relu", &["u"], "a", vec![]),
        node("Reshape", &["a", "out"], "y", vec![]),
    ];
    let parameters = vec![
        signed,
        int64_tensor("target", &[1, 2, 4]),
        int64_tensor("out", &[1, 1, 2, 4]),
    ];

    let actual = run(nodes, parameters)?;

    let expected = [1.0, 0.0, 3.0, 0.0, 5.0, 0.0, 7.0, 0.0];
    assert_close!("viewed", actual, expected, &[1, 1, 2, 4]);
    Ok(())
}

/// Flatten at axis 0 of the [2,3] ramp is the one row [1..6] under a unit
/// axis; squeezing that axis leaves the six cells in order.
#[test]
fn squeeze_of_a_flatten_at_axis_zero_keeps_the_row() -> TestResult {
    let nodes = vec![
        node("Flatten", &["x"], "f", vec![int_attribute("axis", 0)]),
        node("Squeeze", &["f"], "s", vec![ints_attribute("axes", &[0])]),
        node("Reshape", &["s", "target"], "y", vec![]),
    ];
    let parameters = vec![ramp("x", &[2, 3]), int64_tensor("target", &[6])];

    let actual = run(nodes, parameters)?;

    assert_close!("viewed", actual, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[6]);
    Ok(())
}

/// Unsqueeze leaves the [3,3] ramp viewed as [1,1,3,3]; the order-one norm
/// over each 2x2 window sums the window: 1+2+4+5, 2+3+5+6, 4+5+7+8, 5+6+8+9.
#[test]
fn lp_pool_of_an_unsqueezed_image_sums_each_window() -> TestResult {
    let pool = node(
        "LpPool",
        &["u"],
        "y",
        vec![
            ints_attribute("kernel_shape", &[2, 2]),
            int_attribute("p", 1),
        ],
    );
    let nodes = vec![unsqueeze("x", "u", &[0, 1]), pool];

    let actual = run(nodes, vec![ramp("x", &[3, 3])])?;

    assert_close!("viewed", actual, [12.0, 16.0, 24.0, 28.0], &[1, 1, 2, 2]);
    Ok(())
}

/// The reshape merges [1,2,2,2] into the rows [1,2,3,4] and [1,2,3,4]; the
/// softmax copies the merged value and normalizes each row to
/// e^(k-4) / (e^-3 + e^-2 + e^-1 + 1).
#[test]
fn softmax_of_a_reshape_merged_value_normalizes_each_row() -> TestResult {
    let rows = float_tensor(
        "x",
        &[1, 2, 2, 2],
        &[1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
    );
    let nodes = vec![
        node("Reshape", &["x", "target"], "r", vec![]),
        node("Softmax", &["r"], "y", vec![int_attribute("axis", 2)]),
    ];
    let parameters = vec![rows, int64_tensor("target", &[1, 2, 4])];

    let actual = run(nodes, parameters)?;

    let row = [0.032_058_6, 0.087_144_3, 0.236_882_8, 0.643_914_3];
    let expected: Vec<ConstantLiteral> = row.iter().chain(row.iter()).copied().collect();
    assert_close!("viewed", actual, expected, &[1, 2, 4]);
    Ok(())
}

/// The reshape merges [1,2,2,2] into the rows [1,2,3,4] and [5,6,7,8]; the
/// concat joins each with the plain row [10,20,30,40] and [50,60,70,80].
#[test]
fn concat_of_a_reshape_merged_value_and_a_plain_one_joins_each_row() -> TestResult {
    let other = float_tensor(
        "other",
        &[1, 2, 4],
        &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
    );
    let nodes = vec![
        node("Reshape", &["x", "target"], "r", vec![]),
        node(
            "Concat",
            &["r", "other"],
            "y",
            vec![int_attribute("axis", 2)],
        ),
    ];
    let parameters = vec![
        ramp("x", &[1, 2, 2, 2]),
        int64_tensor("target", &[1, 2, 4]),
        other,
    ];

    let actual = run(nodes, parameters)?;

    let expected = [
        1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0, 5.0, 6.0, 7.0, 8.0, 50.0, 60.0, 70.0, 80.0,
    ];
    assert_close!("viewed", actual, expected, &[1, 2, 8]);
    Ok(())
}

fn counted(name: &'static str, dims: &[i64]) -> TensorProto<'static> {
    let count: i64 = dims.iter().product();
    let data: Vec<ConstantLiteral> = (1..=count).map(|value| value as ConstantLiteral).collect();
    float_tensor(name, dims, &data)
}

/// [2,3,5] flattened at axis 1 is [2,15]: row r holds x[r,j,k] at column
/// 5j+k. A [3,5] scale flattened at axis 0 is [1,15] with column 5j+k holding
/// s[j,k], so the product at (r, 5j+k) is x[r,j,k]*s[j,k]: counting values give
/// (c+1)*(c+1) for row 0 and (16+c)*(c+1) for row 1, c = 5j+k.
#[test]
fn a_flattened_scale_over_other_merged_axes_multiplies_each_flattened_column() -> TestResult {
    let nodes = vec![
        node("Flatten", &["x"], "fx", vec![int_attribute("axis", 1)]),
        node("Flatten", &["s"], "fs", vec![int_attribute("axis", 0)]),
        node("Mul", &["fx", "fs"], "y", vec![]),
    ];
    let parameters = vec![counted("x", &[2, 3, 5]), counted("s", &[3, 5])];

    let actual = run(nodes, parameters)?;

    let expected = [
        1.0, 4.0, 9.0, 16.0, 25.0, 36.0, 49.0, 64.0, 81.0, 100.0, 121.0, 144.0, 169.0, 196.0,
        225.0, 16.0, 34.0, 54.0, 76.0, 100.0, 126.0, 154.0, 184.0, 216.0, 250.0, 286.0, 324.0,
        364.0, 406.0, 450.0,
    ];
    assert_close!("flattened scale", actual, expected, &[2, 15]);
    Ok(())
}

/// A [2,2] scale flattened at axis 0 is the row [1,2,3,4]; it broadcasts
/// over the three rows of a plain [3,4] counting input: column c scales by c+1.
#[test]
fn a_flattened_row_broadcasts_over_a_plain_operand_of_more_rows() -> TestResult {
    let nodes = vec![
        node("Flatten", &["s"], "fs", vec![int_attribute("axis", 0)]),
        node("Mul", &["p", "fs"], "y", vec![]),
    ];
    let parameters = vec![counted("p", &[3, 4]), counted("s", &[2, 2])];

    let actual = run(nodes, parameters)?;

    let expected = [
        1.0, 4.0, 9.0, 16.0, 5.0, 12.0, 21.0, 32.0, 9.0, 20.0, 33.0, 48.0,
    ];
    assert_close!("flattened row", actual, expected, &[3, 4]);
    Ok(())
}
