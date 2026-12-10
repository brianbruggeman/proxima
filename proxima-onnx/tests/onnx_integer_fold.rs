//! Integer elementwise ops over lower-time constants fold at lower time: the
//! `Shape`-derived arithmetic a `CenterCropPad` function body computes its
//! pads and crop bounds with. Values are int64, the type those graphs use;
//! each case has a control that alters the expected value and must differ.

use std::error::Error;

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{GraphProto, NodeProto, TensorProto, ValueInfoProto};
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

fn fold_of(
    op_type: &'static str,
    operands: [(&'static str, &[i64]); 2],
) -> Result<Vec<ConstantLiteral>, Box<dyn Error>> {
    let node = NodeProto {
        input: vec![operands[0].0, operands[1].0],
        output: vec!["y"],
        op_type,
        name: op_type,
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
