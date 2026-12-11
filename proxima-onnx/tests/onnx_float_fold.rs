//! Float elementwise ops over lower-time scalars fold at lower time: the trip
//! count the expanded `Range` function body computes from its graph inputs
//! (`Sub`, `Cast`, `Div`, `Ceil`, `Relu`, `Cast`). Each case runs the real ONNX
//! `test_range_*_expanded` node-test model with its own input and output
//! tensors (`fixtures/node_tensors/<test>.model.onnx` and `.pb`), so the
//! element type of every case, half-width ones included, comes from the model.
//! Each case has a control that alters the expected value and must differ.

use std::collections::BTreeMap;
use std::error::Error;

use proxima_onnx::lower::{
    NamedTensors, lower_graph, lower_graph_pinned_with_values, lower_time_inputs,
};
use proxima_onnx::{
    AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto, decode_model_proto,
    decode_numeric_tensor, decode_tensor,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

type TestResult = Result<(), Box<dyn Error>>;

macro_rules! node_bytes {
    ($name:literal, $file:literal) => {
        include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file))
    };
}

macro_rules! node_values {
    ($name:literal, $file:literal) => {{
        let tensor = decode_tensor(node_bytes!($name, $file))?;
        decode_numeric_tensor(&tensor)?
    }};
}

// lowers the node-test model with its three inputs pinned and returns the evaluated output
fn evaluated_range(
    model: &[u8],
    inputs: [Vec<ConstantLiteral>; 3],
) -> Result<Vec<ConstantLiteral>, Box<dyn Error>> {
    let decoded = decode_model_proto(model)?;
    let graph = decoded.graph.ok_or("the node-test model has a graph")?;
    assert_eq!(
        lower_time_inputs(&graph).into_iter().collect::<Vec<_>>(),
        ["delta", "limit", "start"],
        "the trip count's bounds are lower-time inputs"
    );
    let names = ["start", "limit", "delta"];
    let values: NamedTensors = names
        .iter()
        .zip(inputs)
        .map(|(name, data)| ((*name).to_string(), data))
        .collect();
    let lowered = lower_graph_pinned_with_values(&graph, &BTreeMap::new(), &values)?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])?;
    let (buffer, _shape) = evaluated
        .get_typed(output)
        .ok_or("the range output is absent")?;
    Ok(buffer.to_words().ok_or("the range output has words")?)
}

macro_rules! range_case {
    ($name:literal) => {{
        let model: &[u8] = node_bytes!($name, "model.onnx");
        let inputs = [
            node_values!($name, "input_0.pb"),
            node_values!($name, "input_1.pb"),
            node_values!($name, "input_2.pb"),
        ];
        (
            evaluated_range(model, inputs)?,
            node_values!($name, "output_0.pb"),
        )
    }};
}

fn nudged(expected: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
    expected.iter().map(|value| value + 1.0).collect()
}

#[test]
fn a_full_width_float_range_folds_its_trip_count() -> TestResult {
    let (range, expected) = range_case!("test_range_float_type_positive_delta_expanded");

    assert_eq!(range, expected);
    assert_ne!(range, nudged(&expected), "control: the values differ");
    Ok(())
}

#[test]
fn a_two_byte_float_range_folds_its_trip_count() -> TestResult {
    let (range, expected) = range_case!("test_range_float16_type_positive_delta_expanded");

    assert_eq!(range, expected);
    assert_ne!(range, nudged(&expected), "control: the values differ");
    Ok(())
}

#[test]
fn a_truncated_mantissa_float_range_folds_its_trip_count() -> TestResult {
    let (range, expected) = range_case!("test_range_bfloat16_type_positive_delta_expanded");

    assert_eq!(range, expected);
    assert_ne!(range, nudged(&expected), "control: the values differ");
    Ok(())
}

#[test]
fn an_integer_range_with_a_negative_delta_folds_its_trip_count() -> TestResult {
    let (range, expected) = range_case!("test_range_int32_type_negative_delta_expanded");

    assert_eq!(range, expected);
    assert_ne!(range, nudged(&expected), "control: the values differ");
    Ok(())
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
        name: output,
        attribute,
        ..NodeProto::default()
    }
}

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

// the attention `_expanded` body pads its mask with `-inf` cast like the mask
fn padded_with_cast_like_graph() -> GraphProto<'static> {
    let negative_infinity = AttributeProto {
        name: "value",
        t: Some(float_tensor("", &[], &[ConstantLiteral::NEG_INFINITY])),
        ..AttributeProto::default()
    };
    let pads = TensorProto {
        dims: vec![2],
        data_type: 7,
        int64_data: vec![0, 2],
        name: "pads",
        ..TensorProto::default()
    };
    GraphProto {
        node: vec![
            node(
                "Constant",
                &[],
                "negative_infinity",
                vec![negative_infinity],
            ),
            node("CastLike", &["negative_infinity", "mask"], "fill", vec![]),
            node("Pad", &["mask", "pads", "fill"], "padded", vec![]),
        ],
        name: "padded_mask",
        initializer: vec![float_tensor("mask", &[3], &[1.0, 2.0, 3.0]), pads],
        output: vec![ValueInfoProto {
            name: "padded",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

#[test]
fn a_pad_fill_cast_like_the_mask_folds_to_a_lower_time_constant() -> TestResult {
    let lowered = lower_graph(&padded_with_cast_like_graph())?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])?;

    let (data, _shape) = evaluated.get(output).ok_or("the padded output is absent")?;
    let infinity = ConstantLiteral::NEG_INFINITY;
    assert_eq!(data, [1.0, 2.0, 3.0, infinity, infinity]);
    assert_ne!(
        data,
        [1.0, 2.0, 3.0, 0.0, 0.0],
        "control: the fill is not zero"
    );
    Ok(())
}
