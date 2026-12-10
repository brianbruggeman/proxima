//! `Reshape` over runs of merged or split axes at any position (the GQA KV
//! head repeat merges a middle pair), lowered through
//! [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU backend. A
//! reshape never reorders data: the output is the input in row-major order, so
//! every expectation is the ramp 1..=count itself. Each case carries the
//! altered-expected control from `assert_close!`.

use std::error::Error;

use proxima_numeric::{DType, NumericFormat};
use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{
    Dimension, DimensionValue, GraphProto, NodeProto, TensorProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::Op;
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;
type TestResult = Result<(), Box<dyn Error>>;

fn ramp(name: &'static str, dims: &[i64]) -> TensorProto<'static> {
    let count: i64 = dims.iter().product();
    let data: Vec<ConstantLiteral> = (1..=count).map(|value| value as ConstantLiteral).collect();
    TensorProto {
        dims: dims.to_vec(),
        data_type: 1,
        float_data: data,
        name,
        ..TensorProto::default()
    }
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

fn graph(dims: &[i64], target: &[i64]) -> GraphProto<'static> {
    let reshape = NodeProto {
        input: vec!["x", "target"],
        output: vec!["y"],
        op_type: "Reshape",
        name: "Reshape",
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![reshape],
        name: "reshape_runs",
        initializer: vec![ramp("x", dims), int64_tensor("target", target)],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn reshaped(
    dims: &[i64],
    target: &[i64],
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), Box<dyn Error>> {
    let lowered = lower_graph(&graph(dims, target))?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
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

fn row_major(count: i64) -> Vec<ConstantLiteral> {
    (1..=count).map(|value| value as ConstantLiteral).collect()
}

/// [1,2,3,2] -> [1,6,2] merges the middle pair (2,3). Output cell [0][h][d]
/// with h = 3a + b reads input [0][a][b][d] = 6a + 2b + d + 1 = 2h + d + 1,
/// which is the row-major position itself: 1, 2, ..., 12.
#[test]
fn a_middle_pair_merges_to_the_row_major_order() -> TestResult {
    let actual = reshaped(&[1, 2, 3, 2], &[1, 6, 2])?;

    assert_close!("middle pair", actual, row_major(12), &[1, 6, 2]);
    Ok(())
}

/// [2,2,2,3] -> [2,4,3] merges (2,2) between a kept lead and a kept tail.
/// Output [n][h][d], h = 2a + b, reads input [n][a][b][d] = 12n + 6a + 3b +
/// d + 1 = 12n + 3h + d + 1: 1..24 in order.
#[test]
fn a_middle_merge_keeps_the_following_axis() -> TestResult {
    let actual = reshaped(&[2, 2, 2, 3], &[2, 4, 3])?;

    assert_close!("middle merge", actual, row_major(24), &[2, 4, 3]);
    Ok(())
}

/// [2,6,3] -> [2,2,3,3] splits the middle axis 6 into (2,3). Output
/// [n][a][b][d] reads input [n][3a+b][d] = 18n + 9a + 3b + d + 1: 1..36.
#[test]
fn a_middle_split_keeps_the_following_axis() -> TestResult {
    let actual = reshaped(&[2, 6, 3], &[2, 2, 3, 3])?;

    assert_close!("middle split", actual, row_major(36), &[2, 2, 3, 3]);
    Ok(())
}

/// [2,2,3,2,2] -> [2,12,2] merges three axes (2,3,2) into h = 6a + 2b + c,
/// and output [n][h][d] reads 24n + 12a + 4b + 2c + d + 1 = 24n + 2h + d + 1.
#[test]
fn a_run_of_three_axes_merges_in_order() -> TestResult {
    let actual = reshaped(&[2, 2, 3, 2, 2], &[2, 12, 2])?;

    assert_close!("three axes", actual, row_major(48), &[2, 12, 2]);
    Ok(())
}

/// [2,3,4] -> [6,2,2] merges (2,3) to 6 and splits 4 to (2,2) in one
/// reshape; the row-major order is unchanged: 1..24.
#[test]
fn a_merge_run_and_a_split_run_share_one_reshape() -> TestResult {
    let actual = reshaped(&[2, 3, 4], &[6, 2, 2])?;

    assert_close!("merge and split", actual, row_major(24), &[6, 2, 2]);
    Ok(())
}

/// [1,15] -> [3,5] is one run: merge (1,15) to p = c (the unit axis adds
/// nothing), then split p over (3,5): output [a][b] reads p = 5a + b, which is
/// input [0][5a + b] = 5a + b + 1, the row-major position itself: 1..15.
#[test]
fn a_unit_row_merges_then_splits_into_two_axes() -> TestResult {
    let actual = reshaped(&[1, 15], &[3, 5])?;

    assert_close!("unit row split", actual, row_major(15), &[3, 5]);
    Ok(())
}

/// [2,6] -> [3,4] has two axes on both sides: merge to p = 6r + c (12
/// cells), then split p over (3,4): output [a][b] reads p = 4a + b, input
/// value 4a + b + 1. The order never changes: 1..12.
#[test]
fn two_axes_on_both_sides_merge_then_split() -> TestResult {
    let actual = reshaped(&[2, 6], &[3, 4])?;

    assert_close!("both sides span two", actual, row_major(12), &[3, 4]);
    Ok(())
}

/// Control: an altered expectation for the merge-then-split run must fail.
#[test]
#[should_panic(expected = "both sides span two")]
fn an_altered_expectation_fails_the_merge_then_split_run() {
    let actual = reshaped(&[2, 6], &[3, 4]).expect("the reshape lowers and evaluates");
    let mut wrong = row_major(12);
    wrong.swap(3, 4);

    assert_close!("both sides span two", actual, wrong, &[3, 4]);
}

/// Control: the same case must not be accepted by an altered expectation.
#[test]
#[should_panic(expected = "middle pair")]
fn an_altered_expectation_fails_the_middle_pair() {
    let actual = reshaped(&[1, 2, 3, 2], &[1, 6, 2]).expect("the reshape lowers and evaluates");
    let mut wrong = row_major(12);
    wrong[11] = 13.0;

    assert_close!("middle pair", actual, wrong, &[1, 6, 2]);
}

/// [2,3] -> [2,3,1] appends a unit axis after the kept pair: the last run is
/// 3 -> (3,1), and the row-major order is still 1..6.
#[test]
fn a_trailing_unit_axis_joins_the_last_run() -> TestResult {
    let actual = reshaped(&[2, 3], &[2, 3, 1])?;

    assert_close!("trailing unit", actual, row_major(6), &[2, 3, 1]);
    Ok(())
}

fn graph_over_input(dims: &[i64], target: &[i64]) -> GraphProto<'static> {
    let dimensions = dims
        .iter()
        .map(|&length| Dimension {
            value: Some(DimensionValue::Value(length)),
            denotation: "",
        })
        .collect();
    let input = ValueInfoProto {
        name: "x",
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: 1,
                shape: Some(TensorShapeProto { dim: dimensions }),
            })),
            denotation: "",
        }),
        doc_string: "",
    };
    let reshape = NodeProto {
        input: vec!["x", "target"],
        output: vec!["y"],
        op_type: "Reshape",
        name: "Reshape",
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![reshape],
        name: "reshape_runs_over_input",
        input: vec![input],
        initializer: vec![int64_tensor("target", target)],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn index_iota_dtype(dims: &[i64], target: &[i64]) -> Result<DType, Box<dyn Error>> {
    let lowered = lower_graph(&graph_over_input(dims, target))?;
    lowered
        .program
        .iter()
        .find_map(|op| match op {
            Op::Iota { dtype, .. } => Some(*dtype),
            _ => None,
        })
        .ok_or_else(|| "the reshape built no index iota".into())
}

fn exact_index_limit(dtype: DType) -> Result<i64, Box<dyn Error>> {
    match dtype.format() {
        Some(NumericFormat::Scalar(layout)) => Ok(2i64.pow(u32::from(layout.mantissa_bits) + 1)),
        _ => Err("the index iota has no scalar layout".into()),
    }
}

/// A merge run whose flat extent is above what the index element type holds
/// exactly refuses at lowering, naming both shapes. Lowering only: nothing
/// that size is allocated.
#[test]
fn a_merge_run_past_the_exact_index_range_refuses_naming_both_shapes() -> TestResult {
    let limit = exact_index_limit(index_iota_dtype(&[1, 2, 3, 2], &[1, 6, 2])?)?;
    let dims = [1, limit, 2, 2];
    let target = [1, limit * 2, 2];

    let refusal = lower_graph(&graph_over_input(&dims, &target)).expect_err("past the range");

    let message = refusal.to_string();
    assert!(message.contains(&format!("{dims:?}")), "{message}");
    assert!(message.contains(&format!("{target:?}")), "{message}");
    assert!(message.contains(&limit.to_string()), "{message}");
    Ok(())
}

/// Control: a run at a small extent lowers.
#[test]
fn a_merge_run_at_a_small_extent_lowers() -> TestResult {
    lower_graph(&graph_over_input(&[1, 4, 2, 2], &[1, 8, 2]))?;
    Ok(())
}

/// Control: a run exactly at the limit still lowers.
#[test]
fn a_merge_run_at_the_exact_index_limit_lowers() -> TestResult {
    let limit = exact_index_limit(index_iota_dtype(&[1, 2, 3, 2], &[1, 6, 2])?)?;

    lower_graph(&graph_over_input(&[1, limit / 2, 2, 2], &[1, limit, 2]))?;
    Ok(())
}
