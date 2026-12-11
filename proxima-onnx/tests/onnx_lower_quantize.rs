//! `DequantizeLinear`, `QuantizeLinear` and `DynamicQuantizeLinear` lowered through
//! [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU backend.
//! Expected values are the node tests' (`test_dequantizelinear*`,
//! `test_quantizelinear*`, `test_dynamicquantizelinear*`, decoded from their .pb files) written as
//! literals; every comparison goes through the shared `assert_close!`, which
//! also asserts that an altered expectation does not match. Each tensor is a
//! live graph input that names its ONNX element type id on the wire, the form
//! the node tests feed; no scalar type is spelled.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

const WIRE_FLOAT: i32 = 1;
const WIRE_UINT8: i32 = 2;
const WIRE_UINT16: i32 = 4;
const WIRE_INT16: i32 = 5;
const WIRE_BOOL: i32 = 9;
const WIRE_FLOAT8E4M3FN: i32 = 17;
const WIRE_FLOAT8E5M2: i32 = 19;
const WIRE_FLOAT4E2M1: i32 = 23;

/// One live graph input: its name, dims, ONNX element type id and elements.
struct Feed {
    name: &'static str,
    dims: Vec<i64>,
    wire: i32,
    words: Vec<ConstantLiteral>,
}

fn feed(name: &'static str, dims: &[i64], wire: i32, words: &[ConstantLiteral]) -> Feed {
    Feed {
        name,
        dims: dims.to_vec(),
        wire,
        words: words.to_vec(),
    }
}

fn input_info(feed: &Feed) -> ValueInfoProto<'static> {
    let dim = |extent: i64| Dimension {
        value: Some(DimensionValue::Value(extent)),
        denotation: "",
    };
    ValueInfoProto {
        name: feed.name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: feed.wire,
                shape: Some(TensorShapeProto {
                    dim: feed.dims.iter().map(|&extent| dim(extent)).collect(),
                }),
            })),
            denotation: "",
        }),
        doc_string: "",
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
    op_type: &'static str,
    attribute: Vec<AttributeProto<'static>>,
    feeds: &[Feed],
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    let graph = GraphProto {
        node: vec![NodeProto {
            input: feeds.iter().map(|each| each.name).collect(),
            output: vec!["y"],
            op_type,
            name: op_type,
            attribute,
            ..NodeProto::default()
        }],
        name: "quantize_graph",
        input: feeds.iter().map(input_info).collect(),
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .graph_inputs
        .iter()
        .zip(feeds)
        .map(|(name, each)| (name.as_str(), each.words.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
        .expect("the lowered program evaluates on the cpu backend");
    let (buffer, _) = evaluated
        .get_typed(output)
        .expect("the graph output is present");
    let words = buffer
        .to_words()
        .expect("the output row reads back as words");
    Ok((words, lowered.graph_output_shapes[0].1.clone()))
}

#[test]
fn dequantize_per_tensor_uint8_matches_the_node_test() {
    let actual = run(
        "DequantizeLinear",
        vec![],
        &[
            feed("x", &[4], WIRE_UINT8, &[0.0, 3.0, 128.0, 255.0]),
            feed("x_scale", &[], WIRE_FLOAT, &[2.0]),
            feed("x_zero_point", &[], WIRE_UINT8, &[128.0]),
        ],
    )
    .expect("DequantizeLinear lowers");

    assert_close!(
        "test_dequantizelinear",
        actual,
        [-256.0, -250.0, 0.0, 254.0],
        vec![4]
    );
}

#[test]
fn dequantize_per_axis_uint8_matches_the_node_test() {
    let actual = run(
        "DequantizeLinear",
        vec![],
        &[
            feed(
                "x",
                &[1, 3, 3, 2],
                WIRE_UINT8,
                &[
                    3.0, 89.0, 34.0, 200.0, 74.0, 59.0, 5.0, 24.0, 24.0, 87.0, 32.0, 13.0, 245.0,
                    99.0, 4.0, 142.0, 121.0, 102.0,
                ],
            ),
            feed("x_scale", &[3], WIRE_FLOAT, &[2.0, 4.0, 5.0]),
            feed("x_zero_point", &[3], WIRE_UINT8, &[84.0, 24.0, 196.0]),
        ],
    )
    .expect("DequantizeLinear lowers");

    assert_close!(
        "test_dequantizelinear_axis",
        actual,
        [
            -162.0, 10.0, -100.0, 232.0, -20.0, -50.0, -76.0, 0.0, 0.0, 252.0, 32.0, -44.0, 245.0,
            -485.0, -960.0, -270.0, -375.0, -470.0
        ],
        vec![1, 3, 3, 2]
    );
}

#[test]
fn dequantize_blocked_uint8_repeats_each_scale_over_its_block() {
    let actual = run(
        "DequantizeLinear",
        vec![int_attribute("axis", 1), int_attribute("block_size", 2)],
        &[
            feed(
                "x",
                &[1, 4, 3, 2],
                WIRE_UINT8,
                &[
                    3.0, 89.0, 34.0, 200.0, 74.0, 59.0, 5.0, 24.0, 24.0, 87.0, 32.0, 13.0, 5.0,
                    12.0, 12.0, 33.0, 65.0, 42.0, 245.0, 99.0, 4.0, 142.0, 121.0, 102.0,
                ],
            ),
            feed(
                "x_scale",
                &[1, 2, 3, 2],
                WIRE_FLOAT,
                &[3.0, 2.0, 4.0, 1.0, 2.0, 2.0, 5.0, 2.0, 4.0, 3.0, 5.0, 2.0],
            ),
            feed(
                "x_zero_point",
                &[1, 2, 3, 2],
                WIRE_UINT8,
                &[1.0, 0.0, 0.0, 1.0, 2.0, 20.0, 3.0, 2.0, 4.0, 3.0, 15.0, 2.0],
            ),
        ],
    )
    .expect("blocked DequantizeLinear lowers");

    assert_close!(
        "test_dequantizelinear_blocked",
        actual,
        [
            6.0, 178.0, 136.0, 199.0, 144.0, 78.0, 12.0, 48.0, 96.0, 86.0, 60.0, -14.0, 10.0, 20.0,
            32.0, 90.0, 250.0, 80.0, 1210.0, 194.0, 0.0, 417.0, 530.0, 200.0
        ],
        vec![1, 4, 3, 2]
    );
}

#[test]
fn dequantize_int16_reads_a_negative_zero_point() {
    let actual = run(
        "DequantizeLinear",
        vec![],
        &[
            feed("x", &[4], WIRE_INT16, &[-300.0, -30.0, -1025.0, 1270.0]),
            feed("x_scale", &[], WIRE_FLOAT, &[2.0]),
            feed("x_zero_point", &[], WIRE_INT16, &[-1024.0]),
        ],
    )
    .expect("DequantizeLinear lowers");

    assert_close!(
        "test_dequantizelinear_int16",
        actual,
        [1448.0, 1988.0, -2.0, 4588.0],
        vec![4]
    );
}

#[test]
fn dequantize_uint16_reads_a_zero_point_above_the_signed_range() {
    let actual = run(
        "DequantizeLinear",
        vec![],
        &[
            feed(
                "x",
                &[4],
                WIRE_UINT16,
                &[30000.0, 31000.0, 32768.0, 33000.0],
            ),
            feed("x_scale", &[], WIRE_FLOAT, &[2.0]),
            feed("x_zero_point", &[], WIRE_UINT16, &[32767.0]),
        ],
    )
    .expect("DequantizeLinear lowers");

    assert_close!(
        "test_dequantizelinear_uint16",
        actual,
        [-5534.0, -3534.0, 2.0, 466.0],
        vec![4]
    );
}

#[test]
fn dequantize_without_a_zero_point_scales_the_integers() {
    let actual = run(
        "DequantizeLinear",
        vec![],
        &[
            feed("x", &[3], WIRE_UINT8, &[0.0, 1.0, 255.0]),
            feed("x_scale", &[], WIRE_FLOAT, &[0.5]),
        ],
    )
    .expect("DequantizeLinear lowers");

    assert_close!("no zero point", actual, [0.0, 0.5, 127.5], vec![3]);
}

#[test]
fn dequantize_refuses_a_per_axis_scale_of_the_wrong_length() {
    let refusal = run(
        "DequantizeLinear",
        vec![],
        &[
            feed("x", &[1, 3, 1], WIRE_UINT8, &[1.0, 2.0, 3.0]),
            feed("x_scale", &[2], WIRE_FLOAT, &[1.0, 2.0]),
            feed("x_zero_point", &[2], WIRE_UINT8, &[0.0, 0.0]),
        ],
    )
    .expect_err("a two-long scale cannot scale a three-long axis");

    assert!(
        refusal
            .to_string()
            .contains("per-axis parameter of shape [2]"),
        "{refusal}"
    );
}

fn quantize(
    attribute: Vec<AttributeProto<'static>>,
    feeds: &[Feed],
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    run("QuantizeLinear", attribute, feeds)
}

#[test]
fn quantize_per_tensor_uint8_saturates_both_ends_and_rounds_a_tie_to_even() {
    let actual = quantize(
        vec![],
        &[
            feed(
                "x",
                &[6],
                WIRE_FLOAT,
                &[0.0, 2.0, 3.0, 1000.0, -254.0, -1000.0],
            ),
            feed("y_scale", &[], WIRE_FLOAT, &[2.0]),
            feed("y_zero_point", &[], WIRE_UINT8, &[128.0]),
        ],
    )
    .expect("QuantizeLinear lowers");

    assert_close!(
        "test_quantizelinear",
        actual,
        [128.0, 129.0, 130.0, 255.0, 1.0, 0.0],
        vec![6]
    );
}

#[test]
fn quantize_per_axis_uint8_matches_the_node_test() {
    let actual = quantize(
        vec![],
        &[
            feed(
                "x",
                &[1, 3, 3, 2],
                WIRE_FLOAT,
                &[
                    -162.0, 10.0, -100.0, 232.0, -20.0, -50.0, -76.0, 0.0, 0.0, 252.0, 32.0, -44.0,
                    245.0, -485.0, -960.0, -270.0, -375.0, -470.0,
                ],
            ),
            feed("y_scale", &[3], WIRE_FLOAT, &[2.0, 4.0, 5.0]),
            feed("y_zero_point", &[3], WIRE_UINT8, &[84.0, 24.0, 196.0]),
        ],
    )
    .expect("QuantizeLinear lowers");

    assert_close!(
        "test_quantizelinear_axis",
        actual,
        [
            3.0, 89.0, 34.0, 200.0, 74.0, 59.0, 5.0, 24.0, 24.0, 87.0, 32.0, 13.0, 245.0, 99.0,
            4.0, 142.0, 121.0, 102.0
        ],
        vec![1, 3, 3, 2]
    );
}

fn blocked_input() -> Vec<Feed> {
    vec![
        feed(
            "x",
            &[3, 4],
            WIRE_FLOAT,
            &[
                6.0, 12.0, 50.0, 5.0, 1.0, 8.0, 4.0, 5.0, 0.0, 20.0, 10.0, 4.0,
            ],
        ),
        feed(
            "y_scale",
            &[3, 2],
            WIRE_FLOAT,
            &[1.5, 2.5, 3.0, 4.9, 5.1, 6.9],
        ),
    ]
}

#[test]
fn quantize_blocked_asymmetric_adds_a_zero_point_per_block() {
    let mut feeds = blocked_input();
    feeds.push(feed(
        "y_zero_point",
        &[3, 2],
        WIRE_UINT8,
        &[0.0, 1.0, 1.0, 0.0, 2.0, 3.0],
    ));
    let actual = quantize(
        vec![int_attribute("axis", 1), int_attribute("block_size", 2)],
        &feeds,
    )
    .expect("blocked QuantizeLinear lowers");

    assert_close!(
        "test_quantizelinear_blocked_asymmetric",
        actual,
        [4.0, 8.0, 21.0, 3.0, 1.0, 4.0, 1.0, 1.0, 2.0, 6.0, 4.0, 4.0],
        vec![3, 4]
    );
}

#[test]
fn quantize_blocked_symmetric_takes_its_type_from_output_dtype() {
    let mut feeds = blocked_input();
    feeds[0].words[1] = -8.0;
    feeds[0].words[2] = -10.0;
    let actual = quantize(
        vec![
            int_attribute("axis", 1),
            int_attribute("block_size", 2),
            int_attribute("output_dtype", i64::from(WIRE_INT16)),
        ],
        &feeds,
    )
    .expect("blocked QuantizeLinear lowers");

    assert_close!(
        "test_quantizelinear_blocked_symmetric",
        actual,
        [4.0, -5.0, -4.0, 2.0, 0.0, 3.0, 1.0, 1.0, 0.0, 4.0, 1.0, 1.0],
        vec![3, 4]
    );
}

#[test]
fn quantize_int16_clamps_to_the_layout_range_at_both_ends() {
    let actual = quantize(
        vec![],
        &[
            feed(
                "x",
                &[16],
                WIRE_FLOAT,
                &[
                    0.0, -514.0, 3.0, -3.0, 2.9, -2.9, 3.1, -3.1, 65022.0, -66046.0, 65023.0,
                    -66047.0, 65024.0, -66048.0, 70000.0, -70000.0,
                ],
            ),
            feed("y_scale", &[], WIRE_FLOAT, &[2.0]),
            feed("y_zero_point", &[], WIRE_INT16, &[256.0]),
        ],
    )
    .expect("QuantizeLinear lowers");

    assert_close!(
        "test_quantizelinear_int16",
        actual,
        [
            256.0, -1.0, 258.0, 254.0, 257.0, 255.0, 258.0, 254.0, 32767.0, -32767.0, 32767.0,
            -32768.0, 32767.0, -32768.0, 32767.0, -32768.0
        ],
        vec![16]
    );
}

#[test]
fn quantize_uint16_clamps_to_zero_and_the_top_code() {
    let actual = quantize(
        vec![],
        &[
            feed(
                "x",
                &[12],
                WIRE_FLOAT,
                &[
                    0.0, -128.0, 3.0, -3.0, 2.9, -2.9, 3.1, -3.1, 65536.0, -65534.0, 70000.0,
                    -70000.0,
                ],
            ),
            feed("y_scale", &[], WIRE_FLOAT, &[2.0]),
            feed("y_zero_point", &[], WIRE_UINT16, &[32767.0]),
        ],
    )
    .expect("QuantizeLinear lowers");

    assert_close!(
        "test_quantizelinear_uint16",
        actual,
        [
            32767.0, 32703.0, 32769.0, 32765.0, 32768.0, 32766.0, 32769.0, 32765.0, 65535.0, 0.0,
            65535.0, 0.0
        ],
        vec![12]
    );
}

#[test]
fn quantize_rounds_a_half_to_the_even_neighbour() {
    let actual = quantize(
        vec![int_attribute("output_dtype", i64::from(WIRE_INT16))],
        &[
            feed("x", &[6], WIRE_FLOAT, &[0.5, 1.5, 2.5, -0.5, -1.5, -2.5]),
            feed("y_scale", &[], WIRE_FLOAT, &[1.0]),
        ],
    )
    .expect("QuantizeLinear lowers");

    assert_close!(
        "a tie rounds to the even neighbour",
        actual,
        [0.0, 2.0, 2.0, 0.0, -2.0, -2.0],
        vec![6]
    );
}

fn float_target_feeds(wire: i32, scale: &[ConstantLiteral]) -> Vec<Feed> {
    vec![
        feed("x", &[5], WIRE_FLOAT, &[0.0, 1.0, 2.0, 100_000.0, 200.0]),
        feed("y_scale", &[], WIRE_FLOAT, scale),
        feed("y_zero_point", &[], wire, &[0.0]),
    ]
}

#[test]
fn quantize_to_float8_e4m3_saturates_at_the_largest_normal() {
    let actual = quantize(vec![], &float_target_feeds(WIRE_FLOAT8E4M3FN, &[2.0]))
        .expect("QuantizeLinear to float8e4m3fn lowers");

    assert_close!(
        "test_quantizelinear_e4m3fn",
        actual,
        [0.0, 0.5, 1.0, 448.0, 96.0],
        vec![5]
    );
}

#[test]
fn quantize_to_float8_e5m2_rounds_to_the_layout_grid() {
    let actual = quantize(vec![], &float_target_feeds(WIRE_FLOAT8E5M2, &[2.0]))
        .expect("QuantizeLinear to float8e5m2 lowers");

    assert_close!(
        "test_quantizelinear_e5m2",
        actual,
        [0.0, 0.5, 1.0, 49152.0, 96.0],
        vec![5]
    );
}

#[test]
fn quantize_to_float4_e2m1_adds_the_zero_point_and_saturates_per_axis() {
    let actual = quantize(
        vec![int_attribute("axis", 0)],
        &[
            feed(
                "x",
                &[3, 4],
                WIRE_FLOAT,
                &[
                    0.0, 2.5, 4.8, 8.6, -30.0, -20.0, 6.0, 9.0, -0.0, -2.5, -4.8, -8.6,
                ],
            ),
            feed("y_scale", &[3], WIRE_FLOAT, &[2.0, 3.0, 4.0]),
            feed("y_zero_point", &[3], WIRE_FLOAT4E2M1, &[0.0, 0.0, 0.0]),
        ],
    )
    .expect("QuantizeLinear to float4e2m1 lowers");

    assert_close!(
        "test_quantizelinear_float4e2m1",
        actual,
        [
            0.0, 1.0, 2.0, 4.0, -6.0, -6.0, 2.0, 3.0, 0.0, -0.5, -1.0, -2.0
        ],
        vec![3, 4]
    );
}

#[test]
fn quantize_to_float8_e5m2_without_saturate_keeps_the_overflow_as_infinity() {
    let (words, _) = quantize(
        vec![int_attribute("saturate", 0)],
        &float_target_feeds(WIRE_FLOAT8E5M2, &[0.1]),
    )
    .expect("QuantizeLinear to float8e5m2 lowers");

    assert!(words[3].is_infinite(), "{words:?}");
    assert!(words[4].is_finite(), "{words:?}");
}

#[test]
fn quantize_to_float8_e4m3_without_saturate_turns_the_overflow_into_nan() {
    let (words, _) = quantize(
        vec![int_attribute("saturate", 0)],
        &float_target_feeds(WIRE_FLOAT8E4M3FN, &[2.0]),
    )
    .expect("QuantizeLinear to float8e4m3fn lowers");

    assert!(words[3].is_nan(), "{words:?}");
    assert!(words[4].is_finite(), "{words:?}");
}

#[test]
fn quantize_to_a_target_that_is_neither_integer_nor_float_is_refused() {
    let refusal = quantize(
        vec![int_attribute("output_dtype", i64::from(WIRE_BOOL))],
        &[
            feed("x", &[2], WIRE_FLOAT, &[1.0, 2.0]),
            feed("y_scale", &[], WIRE_FLOAT, &[1.0]),
        ],
    )
    .expect_err("a bool target has no integer range");

    assert!(
        refusal.to_string().contains("no integer range"),
        "{refusal}"
    );
}

/// `DynamicQuantizeLinear` over `words` shaped `dims`: its `y`, `y_scale` and
/// `y_zero_point`, each as the words of its row.
fn dynamic_quantize(dims: &[i64], words: &[ConstantLiteral]) -> Vec<Vec<ConstantLiteral>> {
    let outputs = ["y", "y_scale", "y_zero_point"];
    let input = feed("x", dims, WIRE_FLOAT, words);
    let graph = GraphProto {
        node: vec![NodeProto {
            input: vec!["x"],
            output: outputs.to_vec(),
            op_type: "DynamicQuantizeLinear",
            name: "DynamicQuantizeLinear",
            ..NodeProto::default()
        }],
        name: "dynamic_quantize_graph",
        input: vec![input_info(&input)],
        output: outputs
            .iter()
            .map(|&name| ValueInfoProto {
                name,
                ..ValueInfoProto::default()
            })
            .collect(),
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("DynamicQuantizeLinear lowers");
    let named = [(lowered.graph_inputs[0].as_str(), words)];
    let nodes: Vec<_> = lowered
        .graph_outputs
        .iter()
        .map(|(_, node)| *node)
        .collect();
    let evaluated = evaluate_named(&lowered.program, &[], &named, &nodes)
        .expect("the lowered program evaluates on the cpu backend");
    nodes
        .iter()
        .map(|&node| {
            let (buffer, _) = evaluated
                .get_typed(node)
                .expect("the graph output is present");
            buffer
                .to_words()
                .expect("the output row reads back as words")
        })
        .collect()
}

#[test]
fn dynamic_quantize_covers_a_range_that_spans_zero() {
    let rows = dynamic_quantize(&[6], &[0.0, 2.0, -3.0, -2.5, 1.34, 0.5]);

    assert_close!(
        "test_dynamicquantizelinear y",
        rows[0].clone(),
        [153.0, 255.0, 0.0, 26.0, 221.0, 179.0]
    );
    assert_close!("y_scale", rows[1].clone(), [5.0 / 255.0]);
    assert_close!("y_zero_point", rows[2].clone(), [153.0]);
}

#[test]
fn dynamic_quantize_of_negative_data_widens_the_range_up_to_zero() {
    let rows = dynamic_quantize(&[6], &[-1.0, -2.1, -1.3, -2.5, -3.34, -4.0]);

    assert_close!(
        "test_dynamicquantizelinear_max_adjusted y",
        rows[0].clone(),
        [191.0, 121.0, 172.0, 96.0, 42.0, 0.0]
    );
    assert_close!("y_scale", rows[1].clone(), [4.0 / 255.0]);
    assert_close!("y_zero_point", rows[2].clone(), [255.0]);
}

#[test]
fn dynamic_quantize_of_positive_data_widens_the_range_down_to_zero() {
    let rows = dynamic_quantize(
        &[3, 4],
        &[1.0, 2.1, 1.3, 2.5, 3.34, 4.0, 1.5, 2.6, 3.9, 4.0, 3.0, 2.34],
    );

    assert_close!(
        "test_dynamicquantizelinear_min_adjusted y",
        rows[0].clone(),
        [
            64.0, 134.0, 83.0, 159.0, 213.0, 255.0, 96.0, 166.0, 249.0, 255.0, 191.0, 149.0
        ]
    );
    assert_close!("y_scale", rows[1].clone(), [4.0 / 255.0]);
    assert_close!("y_zero_point", rows[2].clone(), [0.0]);
}
