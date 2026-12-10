//! `ConvTranspose` on every spatial rank, with `output_padding`,
//! `output_shape` and `group`, lowered through
//! [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU backend.
//! Expected values are the ONNX node-suite outputs, decoded from each
//! test's `output_0.pb` (`protoc --decode_raw`, little-endian words);
//! each case has a control that alters the expected value and must differ.

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::evaluate_named;

type Outcome = Result<(), String>;

// macros keep the element type inferred from the library calls they reach, never spelled
macro_rules! float_tensor {
    ($name:expr, $dims:expr, $data:expr) => {
        TensorProto {
            dims: $dims.to_vec(),
            data_type: 1,
            float_data: $data.to_vec(),
            name: $name,
            ..TensorProto::default()
        }
    };
}

macro_rules! run_convtranspose {
    ($attribute:expr, $image:expr, $weight:expr) => {{
        let graph = convtranspose_graph($attribute, $image, $weight);
        let lowered = lower_graph(&graph).map_err(|error| format!("{error:?}"))?;
        let named: Vec<_> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .map_err(|error| format!("{error:?}"))?;
        let (data, _) = evaluated.get(output).ok_or("the graph output is missing")?;
        (data.to_vec(), lowered.graph_output_shapes[0].1.clone())
    }};
}

macro_rules! assert_exact {
    ($label:expr, $actual:expr, $expected:expr) => {{
        let actual = $actual;
        let expected = $expected;

        assert_eq!(actual.as_slice(), expected.as_slice(), "{}", $label);
        let mut altered = expected.to_vec();
        altered[0] += 1.0;
        assert_ne!(actual.as_slice(), altered.as_slice(), "{} control", $label);
    }};
}

fn ints_attribute(name: &'static str, values: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        ints: values.to_vec(),
        ..AttributeProto::default()
    }
}

fn convtranspose_node(attribute: Vec<AttributeProto<'static>>) -> NodeProto<'static> {
    NodeProto {
        input: vec!["x", "w"],
        output: vec!["y"],
        op_type: "ConvTranspose",
        name: "convtranspose",
        attribute,
        ..NodeProto::default()
    }
}

fn convtranspose_graph(
    attribute: Vec<AttributeProto<'static>>,
    image: TensorProto<'static>,
    weight: TensorProto<'static>,
) -> GraphProto<'static> {
    GraphProto {
        node: vec![convtranspose_node(attribute)],
        name: "convtranspose_graph",
        initializer: vec![image, weight],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn same_upper_attributes() -> Vec<AttributeProto<'static>> {
    let auto_pad = AttributeProto {
        name: "auto_pad",
        s: b"SAME_UPPER",
        ..AttributeProto::default()
    };
    vec![auto_pad, ints_attribute("output_shape", &[6])]
}

fn output_padding_attributes() -> Vec<AttributeProto<'static>> {
    vec![
        ints_attribute("kernel_shape", &[3, 3]),
        ints_attribute("output_padding", &[1, 1]),
        ints_attribute("output_shape", &[10, 8]),
        ints_attribute("strides", &[3, 2]),
    ]
}

// the lowering's refusal, as its debug text, for a 3 by 3 image and kernel
fn refusal_of(attribute: Vec<AttributeProto<'static>>) -> Result<String, String> {
    let image = float_tensor!("x", [1, 1, 3, 3], [0.0; 9]);
    let weight = float_tensor!("w", [1, 1, 3, 3], [0.0; 9]);
    match lower_graph(&convtranspose_graph(attribute, image, weight)) {
        Err(error) => Ok(format!("{error:?}")),
        Ok(_) => Err("the lowering accepted a refused attribute combination".to_string()),
    }
}

macro_rules! suite_3d_input {
    () => {
        [
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
            16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0,
            30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 40.0, 41.0, 42.0, 43.0,
            44.0, 45.0, 46.0, 47.0, 48.0, 49.0, 50.0, 51.0, 52.0, 53.0, 54.0, 55.0, 56.0, 57.0,
            58.0, 59.0,
        ]
    };
}

macro_rules! suite_3d_channel {
    () => {
        [
            0.0, 1.0, 3.0, 6.0, 9.0, 7.0, 4.0, 5.0, 12.0, 21.0, 27.0, 33.0, 24.0, 13.0, 15.0, 33.0,
            54.0, 63.0, 72.0, 51.0, 27.0, 30.0, 63.0, 99.0, 108.0, 117.0, 81.0, 42.0, 25.0, 52.0,
            81.0, 87.0, 93.0, 64.0, 33.0, 15.0, 31.0, 48.0, 51.0, 54.0, 37.0, 19.0, 20.0, 42.0,
            66.0, 72.0, 78.0, 54.0, 28.0, 50.0, 104.0, 162.0, 174.0, 186.0, 128.0, 66.0, 90.0,
            186.0, 288.0, 306.0, 324.0, 222.0, 114.0, 120.0, 246.0, 378.0, 396.0, 414.0, 282.0,
            144.0, 90.0, 184.0, 282.0, 294.0, 306.0, 208.0, 106.0, 50.0, 102.0, 156.0, 162.0,
            168.0, 114.0, 58.0, 60.0, 123.0, 189.0, 198.0, 207.0, 141.0, 72.0, 135.0, 276.0, 423.0,
            441.0, 459.0, 312.0, 159.0, 225.0, 459.0, 702.0, 729.0, 756.0, 513.0, 261.0, 270.0,
            549.0, 837.0, 864.0, 891.0, 603.0, 306.0, 195.0, 396.0, 603.0, 621.0, 639.0, 432.0,
            219.0, 105.0, 213.0, 324.0, 333.0, 342.0, 231.0, 117.0, 60.0, 122.0, 186.0, 192.0,
            198.0, 134.0, 68.0, 130.0, 264.0, 402.0, 414.0, 426.0, 288.0, 146.0, 210.0, 426.0,
            648.0, 666.0, 684.0, 462.0, 234.0, 240.0, 486.0, 738.0, 756.0, 774.0, 522.0, 264.0,
            170.0, 344.0, 522.0, 534.0, 546.0, 368.0, 186.0, 90.0, 182.0, 276.0, 282.0, 288.0,
            194.0, 98.0, 40.0, 81.0, 123.0, 126.0, 129.0, 87.0, 44.0, 85.0, 172.0, 261.0, 267.0,
            273.0, 184.0, 93.0, 135.0, 273.0, 414.0, 423.0, 432.0, 291.0, 147.0, 150.0, 303.0,
            459.0, 468.0, 477.0, 321.0, 162.0, 105.0, 212.0, 321.0, 327.0, 333.0, 224.0, 113.0,
            55.0, 111.0, 168.0, 171.0, 174.0, 117.0, 59.0,
        ]
    };
}

macro_rules! suite_count_up_9 {
    () => {
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    };
}

macro_rules! suite_tail_channel {
    () => {
        [
            0.0, 0.0, 1.0, 1.0, 3.0, 2.0, 2.0, 0.0, 0.0, 0.0, 1.0, 1.0, 3.0, 2.0, 2.0, 0.0, 0.0,
            0.0, 1.0, 1.0, 3.0, 2.0, 2.0, 0.0, 3.0, 3.0, 7.0, 4.0, 9.0, 5.0, 5.0, 0.0, 3.0, 3.0,
            7.0, 4.0, 9.0, 5.0, 5.0, 0.0, 3.0, 3.0, 7.0, 4.0, 9.0, 5.0, 5.0, 0.0, 6.0, 6.0, 13.0,
            7.0, 15.0, 8.0, 8.0, 0.0, 6.0, 6.0, 13.0, 7.0, 15.0, 8.0, 8.0, 0.0, 6.0, 6.0, 13.0,
            7.0, 15.0, 8.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]
    };
}

macro_rules! suite_group_input {
    () => {
        [
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
            16.0, 17.0,
        ]
    };
}

macro_rules! suite_group_output {
    () => {
        [
            0.0, 1.0, 3.0, 3.0, 2.0, 3.0, 8.0, 15.0, 12.0, 7.0, 9.0, 21.0, 36.0, 27.0, 15.0, 9.0,
            20.0, 33.0, 24.0, 13.0, 6.0, 13.0, 21.0, 15.0, 8.0, 9.0, 19.0, 30.0, 21.0, 11.0, 21.0,
            44.0, 69.0, 48.0, 25.0, 36.0, 75.0, 117.0, 81.0, 42.0, 27.0, 56.0, 87.0, 60.0, 31.0,
            15.0, 31.0, 48.0, 33.0, 17.0,
        ]
    };
}

macro_rules! twice {
    ($channel:expr) => {{
        let channel = $channel;
        let both: Vec<_> = channel.iter().chain(channel.iter()).copied().collect();
        both
    }};
}

// test_convtranspose_1d: X [1,1,3] = 0..2, W [1,2,3] all ones, output [1,2,5]
#[test]
fn onnx_convtranspose_one_spatial_axis_matches_the_node_suite() -> Outcome {
    let (actual, shape) = run_convtranspose!(
        Vec::new(),
        float_tensor!("x", [1, 1, 3], [0.0, 1.0, 2.0]),
        float_tensor!("w", [1, 2, 3], [1.0; 6])
    );

    assert_eq!(shape, vec![1, 2, 5]);
    assert_exact!(
        "test_convtranspose_1d",
        actual,
        [0.0, 1.0, 3.0, 3.0, 2.0, 0.0, 1.0, 3.0, 3.0, 2.0]
    );
    Ok(())
}

// test_convtranspose_3d: X [1,1,3,4,5] = 0..59, W [1,2,3,3,3] all ones,
// output [1,2,5,6,7]; both output channels hold the same 210 values
#[test]
fn onnx_convtranspose_three_spatial_axes_matches_the_node_suite() -> Outcome {
    let (actual, shape) = run_convtranspose!(
        Vec::new(),
        float_tensor!("x", [1, 1, 3, 4, 5], suite_3d_input!()),
        float_tensor!("w", [1, 2, 3, 3, 3], [1.0; 54])
    );

    assert_eq!(shape, vec![1, 2, 5, 6, 7]);
    assert_exact!("test_convtranspose_3d", actual, twice!(suite_3d_channel!()));
    Ok(())
}

// test_convtranspose_kernel_shape: kernel_shape [3,3], output_padding [1,1],
// output_shape [10,8], strides [3,2]; total_padding = 3*2+1+3-10 = 0 and
// 2*2+1+3-8 = 0 per axis, so the output_padding supplies the extra row and column
#[test]
fn onnx_convtranspose_kernel_shape_with_output_padding_matches_the_node_suite() -> Outcome {
    let (actual, shape) = run_convtranspose!(
        output_padding_attributes(),
        float_tensor!("x", [1, 1, 3, 3], suite_count_up_9!()),
        float_tensor!("w", [1, 2, 3, 3], [1.0; 18])
    );

    assert_eq!(shape, vec![1, 2, 10, 8]);
    assert_exact!(
        "test_convtranspose_kernel_shape",
        actual,
        twice!(suite_tail_channel!())
    );
    Ok(())
}

// test_convtranspose_output_shape: output_shape [10,8], strides [3,2], no
// pads and no output_padding; total_padding = 3*2+0+3-10 = -1 and 2*2+0+3-8 = -1,
// the reference keeps zero pads and the extra row and column stay zero
#[test]
fn onnx_convtranspose_output_shape_extends_the_tail_per_the_node_suite() -> Outcome {
    let attribute = vec![
        ints_attribute("output_shape", &[10, 8]),
        ints_attribute("strides", &[3, 2]),
    ];
    let (actual, shape) = run_convtranspose!(
        attribute,
        float_tensor!("x", [1, 1, 3, 3], suite_count_up_9!()),
        float_tensor!("w", [1, 2, 3, 3], [1.0; 18])
    );

    assert_eq!(shape, vec![1, 2, 10, 8]);
    assert_exact!(
        "test_convtranspose_output_shape",
        actual,
        twice!(suite_tail_channel!())
    );
    Ok(())
}

// test_convtranspose_group_2: group 2, X [1,2,3,3] = 0..17, W [2,1,3,3] all
// ones, output [1,2,5,5]
#[test]
fn onnx_convtranspose_two_dimensional_group_matches_the_node_suite() -> Outcome {
    let group = AttributeProto {
        name: "group",
        i: 2,
        ..AttributeProto::default()
    };
    let (actual, shape) = run_convtranspose!(
        vec![group],
        float_tensor!("x", [1, 2, 3, 3], suite_group_input!()),
        float_tensor!("w", [2, 1, 3, 3], [1.0; 18])
    );

    assert_eq!(shape, vec![1, 2, 5, 5]);
    assert_exact!("test_convtranspose_group_2", actual, suite_group_output!());
    Ok(())
}

#[test]
fn onnx_convtranspose_refuses_pads_together_with_output_shape() -> Outcome {
    let message = refusal_of(vec![
        ints_attribute("pads", &[0, 0, 0, 0]),
        ints_attribute("output_shape", &[5, 5]),
    ])?;

    assert!(message.contains("both pads and output_shape"), "{message}");
    Ok(())
}

#[test]
fn onnx_convtranspose_refuses_a_wrong_length_output_shape() -> Outcome {
    let message = refusal_of(vec![ints_attribute("output_shape", &[5, 5, 5])])?;

    assert!(message.contains("output_shape has 3 entries"), "{message}");
    Ok(())
}

#[test]
fn onnx_convtranspose_refuses_same_auto_pad_with_explicit_pads() -> Outcome {
    let message = refusal_of(vec![
        AttributeProto {
            name: "auto_pad",
            s: b"SAME_UPPER",
            ..AttributeProto::default()
        },
        ints_attribute("pads", &[1, 1, 1, 1]),
    ])?;

    assert!(
        message.contains("SAME_UPPER/SAME_LOWER together with explicit pads"),
        "{message}"
    );
    Ok(())
}

// hand-derived from op_conv_transpose.py:38-58 and op_col2im.py:172-182: X
// [1,1,3] = 1,2,3, W [1,1,3] = 1,10,100, strides 1, SAME_UPPER, output_shape
// [6]; total_padding = 1*(3-1) + 0 + ((3-1)*1+1) - 6 = -1, SAME_UPPER gives
// begin = -1//2 = -1 (floor) and end = -1 - (-1) = 0, so
// y[j] = sum of x[b]*w[k] over b + k + 1 = j: y = 0, 1, 12, 123, 230, 300

// hand-derived from op_conv_transpose.py:38-58 and op_col2im.py:172-182: X
// [1,1,3] = 1,2,3, W [1,1,3] = 1,10,100, strides 1, SAME_UPPER, output_shape
// [6]; total_padding = 1*(3-1) + 0 + ((3-1)*1+1) - 6 = -1, SAME_UPPER gives
// begin = -1//2 = -1 (floor) and end = -1 - (-1) = 0, so
// y[j] = sum of x[b]*w[k] over b + k + 1 = j: y = 0, 1, 12, 123, 230, 300
#[test]
fn onnx_convtranspose_same_upper_with_a_negative_total_shifts_the_begin() -> Outcome {
    let (actual, shape) = run_convtranspose!(
        same_upper_attributes(),
        float_tensor!("x", [1, 1, 3], [1.0, 2.0, 3.0]),
        float_tensor!("w", [1, 1, 3], [1.0, 10.0, 100.0])
    );

    assert_eq!(shape, vec![1, 1, 6]);
    assert_exact!(
        "same_upper_negative_total",
        actual,
        [0.0, 1.0, 12.0, 123.0, 230.0, 300.0]
    );
    Ok(())
}
