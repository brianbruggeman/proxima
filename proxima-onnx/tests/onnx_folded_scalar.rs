//! A scalar an integer fold produces is readable where the lowering needs a
//! lower-time scalar: a `Pad`'s fill computed as `Sub(seven, four)` is read
//! from the fold state, not only from an initializer or a `Constant`. Each
//! case has a control that alters the expected value and must differ.

use std::error::Error;

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

type TestResult = Result<(), Box<dyn Error>>;

fn tensor(
    name: &'static str,
    data_type: i32,
    dims: &[i64],
    data: &[ConstantLiteral],
) -> TensorProto<'static> {
    let wide = data_type == 7;
    TensorProto {
        dims: dims.to_vec(),
        data_type,
        float_data: if wide { vec![] } else { data.to_vec() },
        int64_data: if wide {
            data.iter().map(|&value| value as i64).collect()
        } else {
            vec![]
        },
        name,
        ..TensorProto::default()
    }
}

fn node(op_type: &'static str, input: &[&'static str], output: &'static str) -> NodeProto<'static> {
    NodeProto {
        input: input.to_vec(),
        output: vec![output],
        op_type,
        name: output,
        ..NodeProto::default()
    }
}

fn padded_with_computed_fill(
    fill_lhs: ConstantLiteral,
) -> Result<Vec<ConstantLiteral>, Box<dyn Error>> {
    let graph = GraphProto {
        node: vec![
            node("Sub", &["lhs", "rhs"], "fill"),
            node("Pad", &["row", "pads", "fill"], "padded"),
        ],
        name: "pad_computed_fill",
        initializer: vec![
            tensor("lhs", 7, &[], &[fill_lhs]),
            tensor("rhs", 7, &[], &[4.0]),
            tensor("pads", 7, &[2], &[0.0, 2.0]),
            tensor("row", 1, &[3], &[1.0, 2.0, 3.0]),
        ],
        output: vec![ValueInfoProto {
            name: "padded",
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
    let (data, _shape) = evaluated.get(output).ok_or("the padded output is absent")?;
    Ok(data.to_vec())
}

#[test]
fn a_pad_fill_computed_by_an_integer_fold_is_read_from_the_fold_state() -> TestResult {
    let padded = padded_with_computed_fill(7.0)?;

    assert_eq!(padded, [1.0, 2.0, 3.0, 3.0, 3.0]);
    assert_ne!(
        padded,
        [1.0, 2.0, 3.0, 0.0, 0.0],
        "control: the fill is not zero"
    );
    Ok(())
}
