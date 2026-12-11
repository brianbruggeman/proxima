//! `LayerNormalization`, `Gelu`, `Squeeze`, `Expand` and the pointwise
//! activations `Abs`, `Celu`, `Elu`, `HardSigmoid`, `HardSwish`, `LeakyRelu`,
//! `Mish`, `Swish`, `SwiGLU`, `Selu`, `Softplus`, `Softsign`, `ThresholdedRelu`,
//! `Shrink`, `PRelu` and `Clip` lowered through
//! [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU backend.
//! Numeric expectations are hand-derived from the formulas in the ONNX
//! `Operators.md` (cited per case) and written as literals; each numeric
//! case has a control that alters the expected value and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorProto,
    TensorShapeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_onnx::{decode_numeric_tensor, decode_tensor};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

use compare::{TOLERANCE, altered, max_abs_difference};

fn float_tensor(name: &'static str, dims: &[i64], data: &[f32]) -> TensorProto<'static> {
    TensorProto {
        dims: dims.to_vec(),
        data_type: 1,
        float_data: data.to_vec(),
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

fn float_attribute(name: &'static str, value: f32) -> AttributeProto<'static> {
    AttributeProto {
        name,
        f: value,
        ..AttributeProto::default()
    }
}

fn int_attribute(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn ints_attribute(name: &'static str, values: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        ints: values.to_vec(),
        ..AttributeProto::default()
    }
}

fn string_attribute(name: &'static str, value: &'static [u8]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        s: value,
        ..AttributeProto::default()
    }
}

fn run(
    nodes: Vec<NodeProto<'static>>,
    initializer: Vec<TensorProto<'static>>,
) -> Result<(Vec<f32>, Vec<u64>), LowerError> {
    let graph = GraphProto {
        node: nodes,
        name: "extra_graph",
        initializer,
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let named: Vec<(&str, &[f32])> = lowered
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

const LAYER_NORM_INPUT: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0];
const LAYER_NORM_SCALE: [f32; 4] = [1.0, 0.5, 2.0, 1.5];
const LAYER_NORM_BIAS: [f32; 4] = [0.1, -0.2, 0.3, 0.0];

// y = (x - mean) / sqrt(variance + 1e-5) * scale + bias per row: row one has
// mean 2.5 and variance 1.25, row two mean 5 and variance 5.
const LAYER_NORM_WITH_BIAS_EXPECTED: [f32; 8] = [
    -1.241_635_4,
    -0.423_605_9,
    1.194_423_6,
    2.012_453,
    -1.241_639_4,
    -0.423_606_6,
    1.194_426_3,
    2.012_459_2,
];

// epsilon = 0 makes row two a doubling of row one, so both rows normalize
// to the same values: centered / sqrt(variance) = [-1.3416408, -0.4472136,
// 0.4472136, 1.3416408], times scale.
const LAYER_NORM_NO_BIAS_EXPECTED: [f32; 8] = [
    -1.341_640_8,
    -0.223_606_8,
    0.894_427_2,
    2.012_461_2,
    -1.341_640_8,
    -0.223_606_8,
    0.894_427_2,
    2.012_461_2,
];

fn layer_normalization_with_scale_and_bias() -> Vec<f32> {
    let layer_norm = node(
        "LayerNormalization",
        &["x", "scale", "bias"],
        "y",
        vec![int_attribute("axis", -1)],
    );
    let (data, shape) = run(
        vec![layer_norm],
        vec![
            float_tensor("x", &[2, 4], &LAYER_NORM_INPUT),
            float_tensor("scale", &[4], &LAYER_NORM_SCALE),
            float_tensor("bias", &[4], &LAYER_NORM_BIAS),
        ],
    )
    .expect("lower LayerNormalization with scale and bias");
    assert_eq!(shape, vec![2, 4]);
    data
}

fn layer_normalization_without_bias() -> Vec<f32> {
    let layer_norm = node(
        "LayerNormalization",
        &["x", "scale"],
        "y",
        vec![float_attribute("epsilon", 0.0)],
    );
    let (data, shape) = run(
        vec![layer_norm],
        vec![
            float_tensor("x", &[2, 4], &LAYER_NORM_INPUT),
            float_tensor("scale", &[4], &LAYER_NORM_SCALE),
        ],
    )
    .expect("lower LayerNormalization without bias");
    assert_eq!(shape, vec![2, 4]);
    data
}

#[test]
fn onnx_lower_extra_layer_normalization_axis_last_with_scale_and_bias() {
    let actual = layer_normalization_with_scale_and_bias();

    assert!(
        max_abs_difference(&actual, &LAYER_NORM_WITH_BIAS_EXPECTED) <= TOLERANCE,
        "{actual:?}"
    );
}

#[test]
fn onnx_lower_extra_layer_normalization_axis_last_with_scale_and_bias_altered_expected_fails() {
    let actual = layer_normalization_with_scale_and_bias();

    assert!(max_abs_difference(&actual, &altered(&LAYER_NORM_WITH_BIAS_EXPECTED)) > TOLERANCE);
}

#[test]
fn onnx_lower_extra_layer_normalization_without_bias() {
    let actual = layer_normalization_without_bias();

    assert!(
        max_abs_difference(&actual, &LAYER_NORM_NO_BIAS_EXPECTED) <= TOLERANCE,
        "{actual:?}"
    );
}

#[test]
fn onnx_lower_extra_layer_normalization_without_bias_altered_expected_fails() {
    let actual = layer_normalization_without_bias();

    assert!(max_abs_difference(&actual, &altered(&LAYER_NORM_NO_BIAS_EXPECTED)) > TOLERANCE);
}

macro_rules! layer_normalization_with_stash {
    ($stash:expr) => {{
        let layer_norm = node(
            "LayerNormalization",
            &["x", "scale"],
            "y",
            vec![
                float_attribute("epsilon", 0.0),
                int_attribute("stash_type", $stash),
            ],
        );
        run(
            vec![layer_norm],
            vec![
                float_tensor("x", &[2, 4], &LAYER_NORM_INPUT),
                float_tensor("scale", &[4], &LAYER_NORM_SCALE),
            ],
        )
    }};
}

#[test]
fn onnx_lower_extra_layer_normalization_stash_equal_to_input_type_lowers() -> Result<(), LowerError>
{
    let (actual, shape) = layer_normalization_with_stash!(1)?;

    assert_eq!(shape, vec![2, 4]);
    assert!(max_abs_difference(&actual, &LAYER_NORM_NO_BIAS_EXPECTED) <= TOLERANCE);
    Ok(())
}

#[test]
fn onnx_lower_extra_layer_normalization_stash_equal_to_input_type_altered_expected_fails()
-> Result<(), LowerError> {
    let (actual, _) = layer_normalization_with_stash!(1)?;

    assert!(max_abs_difference(&actual, &altered(&LAYER_NORM_NO_BIAS_EXPECTED)) > TOLERANCE);
    Ok(())
}

#[test]
fn onnx_lower_extra_layer_normalization_stash_differing_from_input_type_names_the_ticket() {
    let message = layer_normalization_with_stash!(11)
        .expect_err("a differing stash type refuses")
        .to_string();

    assert!(message.contains("PROXIMAONNX-98"), "{message}");
}

#[test]
fn onnx_lower_extra_layer_normalization_stash_unmapped_id_names_the_id() {
    let message = layer_normalization_with_stash!(999)
        .expect_err("an unmapped stash type refuses")
        .to_string();

    assert!(message.contains("999"), "{message}");
}

// the statistics values below are the node suite's own: input_0 and input_1 of
// test_layer_normalization_2d_axis0, _2d_axis1 and _2d_axis_negative_1 (onnx/backend/test/data/node),
// and their output_1 (Mean) and output_2 (InvStdDev)
macro_rules! statistics_input {
    () => {
        [
            1.764_052_4,
            0.400_157_2,
            0.978_738,
            2.240_893_1,
            1.867_558,
            -0.977_277_9,
            0.950_088_44,
            -0.151_357_2,
            -0.103_218_85,
            0.410_598_52,
            0.144_043_56,
            1.454_273_5,
        ]
    };
}

macro_rules! axis_zero_scale {
    () => {
        [
            0.761_037_7,
            0.121_675_014,
            0.443_863_24,
            0.333_674_34,
            1.494_079_1,
            -0.205_158_26,
            0.313_067_7,
            -0.854_095_76,
            -2.552_989_7,
            0.653_618_6,
            0.864_436_2,
            -0.742_165,
        ]
    };
}

macro_rules! axis_one_scale {
    () => {
        [-0.672_460_44, -0.359_553_16, -0.813_146_3, -1.726_282_6]
    };
}

macro_rules! axis_negative_one_scale {
    () => {
        [-0.907_298_4, 0.051_945_396, 0.729_090_6, 0.128_982_92]
    };
}

macro_rules! row_mean {
    () => {
        [1.345_960_1, 0.422_252_83, 0.476_424_16]
    };
}

macro_rules! row_inv_std_dev {
    () => {
        [1.412_399_3, 0.926_952_54, 1.686_083_4]
    };
}

// Y is named apart and an Identity renames the wanted statistic to the graph output the harness reads
macro_rules! layer_normalization_statistic {
    ($axis:expr, $scale_dims:expr, $scale:expr, $output:expr) => {{
        let layer_norm = NodeProto {
            output: vec!["normalized", "mean", "inv_std_dev"],
            ..node(
                "LayerNormalization",
                &["x", "scale"],
                "normalized",
                vec![int_attribute("axis", $axis)],
            )
        };
        run(
            vec![layer_norm, node("Identity", &[$output], "y", vec![])],
            vec![
                float_tensor("x", &[3, 4], &statistics_input!()),
                float_tensor("scale", $scale_dims, &$scale),
            ],
        )?
    }};
}

#[test]
fn onnx_lower_extra_layer_normalization_mean_axis_zero() -> Result<(), LowerError> {
    let (actual, shape) = layer_normalization_statistic!(0, &[3, 4], axis_zero_scale!(), "mean");

    assert_eq!(shape, vec![1, 1]);
    assert_close!("mean axis 0", actual, [0.748_212_4]);
    Ok(())
}

#[test]
fn onnx_lower_extra_layer_normalization_inv_std_dev_axis_zero() -> Result<(), LowerError> {
    let (actual, shape) =
        layer_normalization_statistic!(0, &[3, 4], axis_zero_scale!(), "inv_std_dev");

    assert_eq!(shape, vec![1, 1]);
    assert_close!("inv_std_dev axis 0", actual, [1.083_743_1]);
    Ok(())
}

#[test]
fn onnx_lower_extra_layer_normalization_mean_axis_one() -> Result<(), LowerError> {
    let (actual, shape) = layer_normalization_statistic!(1, &[4], axis_one_scale!(), "mean");

    assert_eq!(shape, vec![3, 1]);
    assert_close!("mean axis 1", actual, row_mean!());
    Ok(())
}

#[test]
fn onnx_lower_extra_layer_normalization_inv_std_dev_axis_one() -> Result<(), LowerError> {
    let (actual, shape) = layer_normalization_statistic!(1, &[4], axis_one_scale!(), "inv_std_dev");

    assert_eq!(shape, vec![3, 1]);
    assert_close!("inv_std_dev axis 1", actual, row_inv_std_dev!());
    Ok(())
}

#[test]
fn onnx_lower_extra_layer_normalization_mean_axis_negative_one() -> Result<(), LowerError> {
    let (actual, shape) =
        layer_normalization_statistic!(-1, &[4], axis_negative_one_scale!(), "mean");

    assert_eq!(shape, vec![3, 1]);
    assert_close!("mean axis -1", actual, row_mean!());
    Ok(())
}

#[test]
fn onnx_lower_extra_layer_normalization_inv_std_dev_axis_negative_one() -> Result<(), LowerError> {
    let (actual, shape) =
        layer_normalization_statistic!(-1, &[4], axis_negative_one_scale!(), "inv_std_dev");

    assert_eq!(shape, vec![3, 1]);
    assert_close!("inv_std_dev axis -1", actual, row_inv_std_dev!());
    Ok(())
}

const GELU_INPUT: [f32; 5] = [-1.0, 0.0, 0.5, 1.0, 2.0];

// 0.5 * x * (1 + erf(x / sqrt(2))) = x * Phi(x), Phi from the standard
// normal table: Phi(-1) = 0.158655254, Phi(0.5) = 0.691462461,
// Phi(1) = 0.841344746, Phi(2) = 0.977249868.
const GELU_ERF_EXPECTED: [f32; 5] = [-0.158_655_25, 0.0, 0.345_731_23, 0.841_344_8, 1.954_499_7];

// 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3))), evaluated in f64.
const GELU_TANH_EXPECTED: [f32; 5] = [-0.158_808_01, 0.0, 0.345_714, 0.841_192, 1.954_597_7];

fn gelu(attribute: Vec<AttributeProto<'static>>) -> Vec<f32> {
    let (data, shape) = run(
        vec![node("Gelu", &["x"], "y", attribute)],
        vec![float_tensor("x", &[5], &GELU_INPUT)],
    )
    .expect("lower Gelu");
    assert_eq!(shape, vec![5]);
    data
}

#[test]
fn onnx_lower_extra_gelu_erf_default() {
    let actual = gelu(Vec::new());

    assert!(
        max_abs_difference(&actual, &GELU_ERF_EXPECTED) <= TOLERANCE,
        "{actual:?}"
    );
}

#[test]
fn onnx_lower_extra_gelu_erf_default_altered_expected_fails() {
    let actual = gelu(Vec::new());

    assert!(max_abs_difference(&actual, &altered(&GELU_ERF_EXPECTED)) > TOLERANCE);
}

#[test]
fn onnx_lower_extra_gelu_tanh_approximation() {
    let actual = gelu(vec![string_attribute("approximate", b"tanh")]);

    assert!(
        max_abs_difference(&actual, &GELU_TANH_EXPECTED) <= TOLERANCE,
        "{actual:?}"
    );
}

#[test]
fn onnx_lower_extra_gelu_tanh_approximation_altered_expected_fails() {
    let actual = gelu(vec![string_attribute("approximate", b"tanh")]);

    assert!(max_abs_difference(&actual, &altered(&GELU_TANH_EXPECTED)) > TOLERANCE);
}

const SQUEEZE_INPUT: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

#[test]
fn onnx_lower_extra_squeeze_axes_input() {
    let squeeze = node("Squeeze", &["x", "axes"], "squeezed", Vec::new());
    let transpose = node(
        "Transpose",
        &["squeezed"],
        "y",
        vec![ints_attribute("perm", &[1, 0])],
    );

    let (data, shape) = run(
        vec![squeeze, transpose],
        vec![
            float_tensor("x", &[1, 3, 1, 2], &SQUEEZE_INPUT),
            int64_tensor("axes", &[0, 2]),
        ],
    )
    .expect("lower Squeeze with an axes input");

    assert_eq!(shape, vec![2, 3]);
    assert_eq!(data, vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
}

#[test]
fn onnx_lower_extra_squeeze_without_axes_drops_every_unit_dimension() {
    let (data, shape) = run(
        vec![node("Squeeze", &["x"], "y", Vec::new())],
        vec![float_tensor("x", &[1, 3, 1, 2], &SQUEEZE_INPUT)],
    )
    .expect("lower Squeeze without axes");

    assert_eq!(shape, vec![3, 2]);
    assert_eq!(data, SQUEEZE_INPUT.to_vec());
}

#[test]
fn onnx_lower_extra_expand_broadcasts_to_a_larger_shape() {
    let unsqueeze = node(
        "Unsqueeze",
        &["x"],
        "lifted",
        vec![ints_attribute("axes", &[0])],
    );
    let expand = node("Expand", &["lifted", "target"], "y", Vec::new());

    let (data, shape) = run(
        vec![unsqueeze, expand],
        vec![
            float_tensor("x", &[3, 1], &[1.0, 2.0, 3.0]),
            int64_tensor("target", &[2, 3, 4]),
        ],
    )
    .expect("lower Expand over an Unsqueeze view");

    let one_batch = [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0];
    assert_eq!(shape, vec![2, 3, 4]);
    assert_eq!(data, [one_batch, one_batch].concat());
}

#[test]
fn onnx_lower_extra_expand_rejects_a_shape_that_cannot_broadcast() {
    let outcome = run(
        vec![node("Expand", &["x", "target"], "y", Vec::new())],
        vec![
            float_tensor("x", &[3], &[1.0, 2.0, 3.0]),
            int64_tensor("target", &[4]),
        ],
    );

    assert!(
        matches!(&outcome, Err(LowerError::UnsupportedShape { op_type, .. }) if op_type == "Expand"),
        "{outcome:?}"
    );
}

macro_rules! assert_activation_on {
    ($op_type:expr, $attribute:expr, $input:expr, $expected:expr) => {{
        let input = $input;
        let (actual, _) = run(
            vec![node($op_type, &["x"], "y", $attribute)],
            vec![float_tensor("x", &[input.len() as i64], &input)],
        )
        .expect("lower the activation");

        assert_close!($op_type, actual, $expected);
    }};
}

macro_rules! assert_activation {
    ($op_type:expr, $attribute:expr, $expected:expr) => {
        assert_activation_on!($op_type, $attribute, [-3.0, -1.0, 0.0, 1.0, 2.5], $expected)
    };
}

// Operators.md Abs: y = |x|
#[test]
fn onnx_lower_extra_abs_takes_the_magnitude() {
    assert_activation!("Abs", Vec::new(), [3.0, 1.0, 0.0, 1.0, 2.5]);
}

// Operators.md Celu: max(0,x) + min(0, alpha*(exp(x/alpha)-1)); alpha = 2
#[test]
fn onnx_lower_extra_celu_with_alpha() {
    assert_activation!(
        "Celu",
        vec![float_attribute("alpha", 2.0)],
        [-1.553_739_7, -0.786_938_7, 0.0, 1.0, 2.5]
    );
}

// default alpha = 1: x < 0 gives exp(x) - 1
#[test]
fn onnx_lower_extra_celu_default_alpha_is_one() {
    assert_activation!(
        "Celu",
        Vec::new(),
        [-0.950_212_9, -0.632_120_6, 0.0, 1.0, 2.5]
    );
}

#[test]
fn onnx_lower_extra_celu_rejects_zero_alpha() {
    let outcome = run(
        vec![node(
            "Celu",
            &["x"],
            "y",
            vec![float_attribute("alpha", 0.0)],
        )],
        vec![float_tensor("x", &[5], &[-3.0, -1.0, 0.0, 1.0, 2.5])],
    );

    assert!(
        matches!(&outcome, Err(LowerError::UnsupportedShape { op_type, .. }) if op_type == "Celu"),
        "{outcome:?}"
    );
}

// the node suite's test_elu_example: alpha = 2 maps -1 to -1.2642411
#[test]
fn onnx_lower_extra_elu_with_alpha() {
    assert_activation!(
        "Elu",
        vec![float_attribute("alpha", 2.0)],
        [-1.900_425_9, -1.264_241_1, 0.0, 1.0, 2.5]
    );
}

#[test]
fn onnx_lower_extra_elu_default_alpha_is_one() {
    assert_activation!(
        "Elu",
        Vec::new(),
        [-0.950_212_9, -0.632_120_6, 0.0, 1.0, 2.5]
    );
}

#[test]
fn onnx_lower_extra_elu_rejects_a_non_finite_alpha() {
    let outcome = run(
        vec![node(
            "Elu",
            &["x"],
            "y",
            vec![float_attribute("alpha", ConstantLiteral::NAN)],
        )],
        vec![float_tensor("x", &[5], &[-3.0, -1.0, 0.0, 1.0, 2.5])],
    );

    assert!(
        matches!(&outcome, Err(LowerError::UnsupportedShape { op_type, .. }) if op_type == "Elu"),
        "{outcome:?}"
    );
}

// the node suite's test_hardsigmoid_example: alpha = 0.5, beta = 0.6
#[test]
fn onnx_lower_extra_hard_sigmoid_with_alpha_and_beta() {
    let attribute = vec![float_attribute("alpha", 0.5), float_attribute("beta", 0.6)];

    assert_activation!("HardSigmoid", attribute, [0.0, 0.1, 0.6, 1.0, 1.0]);
}

#[test]
fn onnx_lower_extra_hard_sigmoid_defaults_are_a_fifth_and_a_half() {
    assert_activation!("HardSigmoid", Vec::new(), [0.0, 0.3, 0.5, 0.7, 1.0]);
}

// x * max(0, min(1, x/6 + 0.5))
#[test]
fn onnx_lower_extra_hard_swish() {
    assert_activation!(
        "HardSwish",
        Vec::new(),
        [0.0, -0.333_333_34, 0.0, 0.666_666_7, 2.291_666_7]
    );
}

// the node suite's test_leakyrelu_example: alpha = 0.1
#[test]
fn onnx_lower_extra_leaky_relu_with_alpha() {
    assert_activation!(
        "LeakyRelu",
        vec![float_attribute("alpha", 0.1)],
        [-0.3, -0.1, 0.0, 1.0, 2.5]
    );
}

#[test]
fn onnx_lower_extra_leaky_relu_default_alpha_is_one_hundredth() {
    assert_activation!("LeakyRelu", Vec::new(), [-0.03, -0.01, 0.0, 1.0, 2.5]);
}

// x * tanh(ln(1 + exp(x)))
#[test]
fn onnx_lower_extra_mish() {
    assert_activation!(
        "Mish",
        Vec::new(),
        [-0.145_647_46, -0.303_401_46, 0.0, 0.865_098_4, 2.471_392_3]
    );
}

// x * sigmoid(alpha * x); alpha = 1.5
#[test]
fn onnx_lower_extra_swish_with_alpha() {
    assert_activation!(
        "Swish",
        vec![float_attribute("alpha", 1.5)],
        [-0.032_960_83, -0.182_425_52, 0.0, 0.817_574_5, 2.442_556_6]
    );
}

#[test]
fn onnx_lower_extra_swish_default_alpha_is_one() {
    assert_activation!(
        "Swish",
        Vec::new(),
        [-0.142_277_62, -0.268_941_42, 0.0, 0.731_058_6, 2.310_354_6]
    );
}

macro_rules! run_swiglu {
    ($attribute:expr, $linear_dims:expr, $linear:expr) => {
        run(
            vec![node("SwiGLU", &["a", "b"], "y", $attribute)],
            vec![
                float_tensor("a", &[2, 4], &[1.0, -2.0, 3.0, 4.0, -1.0, 2.0, -3.0, 0.5]),
                float_tensor("b", $linear_dims, &$linear),
            ],
        )
    };
}

// Operators.md SwiGLU example "alpha": y = a * sigmoid(0.5 * a) * b
#[test]
fn onnx_lower_extra_swiglu_with_alpha() {
    let (actual, _) = run_swiglu!(
        vec![float_attribute("alpha", 0.5)],
        &[2, 4],
        [0.5, 1.0, -1.0, 2.0, 2.0, -1.0, 0.5, 1.0]
    )
    .expect("lower SwiGLU");

    assert_close!(
        "SwiGLU",
        actual,
        [
            0.311_229_67,
            -0.537_882_84,
            -2.452_723_4,
            7.046_376_6,
            -0.755_081_34,
            -1.462_117_2,
            -0.273_638_29,
            0.281_088_25
        ]
    );
}

#[test]
fn onnx_lower_extra_swiglu_default_alpha_is_one() {
    let (actual, _) = run_swiglu!(
        Vec::new(),
        &[2, 4],
        [0.5, 1.0, -1.0, 2.0, 2.0, -1.0, 0.5, 1.0]
    )
    .expect("lower SwiGLU");

    assert_close!(
        "SwiGLU",
        actual,
        [
            0.365_529_3,
            -0.238_405_84,
            -2.857_722_4,
            7.856_11,
            -0.537_882_84,
            -1.761_594_2,
            -0.071_138_81,
            0.311_229_67
        ]
    );
}

#[test]
fn onnx_lower_extra_swiglu_rejects_mismatched_shapes() {
    let outcome = run_swiglu!(Vec::new(), &[4], [0.5, 1.0, -1.0, 2.0]);

    assert!(
        matches!(&outcome, Err(LowerError::UnsupportedShape { op_type, .. }) if op_type == "SwiGLU"),
        "{outcome:?}"
    );
}

// node test test_selu_example: alpha = 2, gamma = 3, x = [-1, 0, 1]
#[test]
fn onnx_lower_extra_selu_node_example() {
    assert_activation_on!(
        "Selu",
        vec![float_attribute("alpha", 2.0), float_attribute("gamma", 3.0)],
        [-1.0, 0.0, 1.0],
        [-3.792_723_2, 0.0, 3.0]
    );
}

// gamma * x for x > 0, gamma * alpha * (exp(x) - 1) otherwise; alpha = 2, gamma = 3
#[test]
fn onnx_lower_extra_selu_with_alpha_and_gamma() {
    assert_activation!(
        "Selu",
        vec![float_attribute("alpha", 2.0), float_attribute("gamma", 3.0)],
        [-5.701_277_6, -3.792_723_4, 0.0, 3.0, 7.5]
    );
}

#[test]
fn onnx_lower_extra_selu_defaults_are_the_spec_constants() {
    assert_activation!(
        "Selu",
        Vec::new(),
        [-1.670_568_7, -1.111_330_7, 0.0, 1.050_701, 2.626_752_6]
    );
}

#[test]
fn onnx_lower_extra_selu_rejects_a_non_finite_gamma() {
    let outcome = run(
        vec![node(
            "Selu",
            &["x"],
            "y",
            vec![float_attribute("gamma", ConstantLiteral::INFINITY)],
        )],
        vec![float_tensor("x", &[1], &[1.0])],
    );

    assert!(
        matches!(&outcome, Err(LowerError::UnsupportedShape { reason, .. }) if reason.contains("gamma")),
        "{outcome:?}"
    );
}

// node test test_softplus_example: x = [-1, 0, 1]
// softplus(0) is ln 2, the literal the spec example prints
#[allow(clippy::approx_constant)]
#[test]
fn onnx_lower_extra_softplus_node_example() {
    assert_activation_on!(
        "Softplus",
        Vec::new(),
        [-1.0, 0.0, 1.0],
        [0.313_261_7, 0.693_147_2, 1.313_261_7]
    );
}

// ln(exp(x) + 1); the allow is for ln 2 at x = 0, the spec example's own literal
#[allow(clippy::approx_constant)]
#[test]
fn onnx_lower_extra_softplus() {
    assert_activation!(
        "Softplus",
        Vec::new(),
        [
            0.048_587_35,
            0.313_261_7,
            0.693_147_2,
            1.313_261_7,
            2.578_889_7
        ]
    );
}

// node test test_softsign_example: x = [-1, 0, 1] -> [-0.5, 0, 0.5]
#[test]
fn onnx_lower_extra_softsign_node_example() {
    assert_activation_on!("Softsign", Vec::new(), [-1.0, 0.0, 1.0], [-0.5, 0.0, 0.5]);
}

// x / (1 + |x|)
#[test]
fn onnx_lower_extra_softsign() {
    assert_activation!("Softsign", Vec::new(), [-0.75, -0.5, 0.0, 0.5, 0.714_285_7]);
}

// node test test_thresholdedrelu_example: alpha = 2; x == alpha maps to 0
#[test]
fn onnx_lower_extra_thresholded_relu_node_example() {
    assert_activation_on!(
        "ThresholdedRelu",
        vec![float_attribute("alpha", 2.0)],
        [-1.5, 0.0, 1.2, 2.0, 2.2],
        [0.0, 0.0, 0.0, 0.0, 2.2]
    );
}

// default alpha = 1: x == 1 maps to 0, only 2.5 passes
#[test]
fn onnx_lower_extra_thresholded_relu_default_alpha_is_one() {
    assert_activation!("ThresholdedRelu", Vec::new(), [0.0, 0.0, 0.0, 0.0, 2.5]);
}

// node test test_shrink_hard: lambd = 1.5
#[test]
fn onnx_lower_extra_shrink_node_hard() {
    assert_activation_on!(
        "Shrink",
        vec![float_attribute("lambd", 1.5)],
        [-2.0, -1.0, 0.0, 1.0, 2.0],
        [-2.0, 0.0, 0.0, 0.0, 2.0]
    );
}

// node test test_shrink_soft: lambd = 1.5, bias = 1.5
#[test]
fn onnx_lower_extra_shrink_node_soft() {
    assert_activation_on!(
        "Shrink",
        vec![float_attribute("lambd", 1.5), float_attribute("bias", 1.5)],
        [-2.0, -1.0, 0.0, 1.0, 2.0],
        [-0.5, 0.0, 0.0, 0.0, 0.5]
    );
}

// defaults lambd = 0.5, bias = 0: the boundary values +-0.5 map to 0
#[test]
fn onnx_lower_extra_shrink_defaults() {
    assert_activation_on!(
        "Shrink",
        Vec::new(),
        [-2.0, -0.5, 0.3, 0.5, 2.0],
        [-2.0, 0.0, 0.0, 0.0, 2.0]
    );
}

macro_rules! run_prelu {
    ($x_dims:expr, $x:expr, $slope_dims:expr, $slope:expr) => {
        run(
            vec![node("PRelu", &["x", "slope"], "y", Vec::new())],
            vec![
                float_tensor("x", $x_dims, &$x),
                float_tensor("slope", $slope_dims, &$slope),
            ],
        )
    };
}

// x for x > 0, slope * x otherwise, slope of x's shape
#[test]
fn onnx_lower_extra_prelu_same_shape_slope() {
    let (actual, _) =
        run_prelu!(&[3], [-2.0, -1.0, 3.0], &[3], [0.5, 2.0, 3.0]).expect("lower PRelu");

    assert_close!("PRelu", actual, [-1.0, -2.0, 3.0]);
}

// slope [3] broadcasts over the rows of x [2, 3] (test_prelu_broadcast shape pattern)
#[test]
fn onnx_lower_extra_prelu_broadcasts_slope_over_leading_axes() {
    let (actual, _) = run_prelu!(
        &[2, 3],
        [-3.0, -1.0, 0.0, 1.0, 2.5, -2.0],
        &[3],
        [0.1, 0.25, 0.5]
    )
    .expect("lower PRelu");

    assert_close!("PRelu", actual, [-0.3, -0.25, 0.0, 1.0, 2.5, -1.0]);
}

#[test]
fn onnx_lower_extra_prelu_rejects_a_slope_that_does_not_broadcast_to_x() {
    let outcome = run_prelu!(&[3], [-2.0, -1.0, 3.0], &[2, 3], [0.5; 6]);

    assert!(
        matches!(&outcome, Err(LowerError::UnsupportedShape { op_type, .. }) if op_type == "PRelu"),
        "{outcome:?}"
    );
}

macro_rules! run_clip {
    ($inputs:expr, $attribute:expr, $bounds:expr) => {{
        let mut initializer = vec![float_tensor("x", &[3], &[-2.0, 0.0, 2.0])];
        initializer.extend(
            $bounds
                .iter()
                .map(|&(name, bound)| float_tensor(name, &[], &[bound])),
        );
        run(vec![node("Clip", $inputs, "y", $attribute)], initializer)
    }};
}

// node test test_clip_example: min = -1, max = 1
#[test]
fn onnx_lower_extra_clip_node_example() {
    let (actual, _) = run_clip!(
        &["x", "min", "max"],
        Vec::new(),
        [("min", -1.0), ("max", 1.0)]
    )
    .expect("lower Clip");

    assert_close!("Clip", actual, [-1.0, 0.0, 1.0]);
}

// absent bound inputs (empty name) leave that side open
#[test]
fn onnx_lower_extra_clip_min_only() {
    let (actual, _) = run_clip!(&["x", "min"], Vec::new(), [("min", -1.0)]).expect("lower Clip");

    assert_close!("Clip", actual, [-1.0, 0.0, 2.0]);
}

#[test]
fn onnx_lower_extra_clip_max_only() {
    let (actual, _) = run_clip!(&["x", "", "max"], Vec::new(), [("max", 1.0)]).expect("lower Clip");

    assert_close!("Clip", actual, [-2.0, 0.0, 1.0]);
}

// spec: min > max sets every element to max
#[test]
fn onnx_lower_extra_clip_min_greater_than_max_yields_max() {
    let (actual, _) = run_clip!(
        &["x", "min", "max"],
        Vec::new(),
        [("min", 2.0), ("max", 1.0)]
    )
    .expect("lower Clip");

    assert_close!("Clip", actual, [1.0, 1.0, 1.0]);
}

// opset 6 form: bounds are attributes
#[test]
fn onnx_lower_extra_clip_attribute_bounds() {
    let (actual, _) = run_clip!(
        &["x"],
        vec![float_attribute("min", -1.0), float_attribute("max", 1.0)],
        [("", 0.0); 0]
    )
    .expect("lower Clip");

    assert_close!("Clip", actual, [-1.0, 0.0, 1.0]);
}

#[test]
fn onnx_lower_extra_clip_without_bounds_is_the_identity() {
    let (actual, _) = run_clip!(&["x"], Vec::new(), [("", 0.0); 0]).expect("lower Clip");

    assert_close!("Clip", actual, [-2.0, 0.0, 2.0]);
}

#[test]
fn onnx_lower_extra_clip_rejects_a_non_finite_attribute_bound() {
    let outcome = run_clip!(
        &["x"],
        vec![float_attribute("max", ConstantLiteral::NAN)],
        [("", 0.0); 0]
    );

    assert!(
        matches!(&outcome, Err(LowerError::UnsupportedShape { reason, .. }) if reason.contains("max")),
        "{outcome:?}"
    );
}

// macros keep the element type inferred from float_tensor and run, never spelled
macro_rules! reduce {
    ($op_type:expr, $attribute:expr, $axes:expr, $shape:expr, $data:expr) => {{
        let axes: Option<&[i64]> = $axes;
        let mut initializer = vec![float_tensor("x", $shape, $data)];
        let mut inputs = vec!["x"];
        if let Some(axes) = axes {
            initializer.push(int64_tensor("axes", axes));
            inputs.push("axes");
        }
        run(vec![node($op_type, &inputs, "y", $attribute)], initializer)
    }};
}

macro_rules! reduce_example {
    ($op_type:expr, $attribute:expr, $axes:expr) => {
        reduce!(
            $op_type,
            $attribute,
            $axes,
            &[3, 2, 2],
            &[
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0
            ]
        )
    };
}

fn assert_rejected<T: core::fmt::Debug>(
    outcome: &Result<(T, Vec<u64>), LowerError>,
    op_type: &str,
    reason: &str,
) {
    assert!(
        matches!(outcome, Err(LowerError::UnsupportedShape { op_type: found, reason: text, .. }) if found == op_type && text.contains(reason)),
        "{outcome:?}"
    );
}

// node test test_reduce_l1_do_not_keepdims_example: axes = [2], keepdims = 0
#[test]
fn onnx_lower_extra_reduce_l1_do_not_keepdims() {
    let (actual, shape) =
        reduce_example!("ReduceL1", vec![int_attribute("keepdims", 0)], Some(&[2]))
            .expect("lower ReduceL1");

    assert_close!("ReduceL1", actual, [3.0, 7.0, 11.0, 15.0, 19.0, 23.0]);
    assert_eq!(shape, vec![3, 2]);
}

// node test test_reduce_l1_negative_axes_keep_dims_example: axes = [-1], keepdims = 1 (default)
#[test]
fn onnx_lower_extra_reduce_l1_negative_axis_keepdims() {
    let (actual, _) = reduce_example!("ReduceL1", Vec::new(), Some(&[-1])).expect("lower ReduceL1");

    assert_close!("ReduceL1", actual, [3.0, 7.0, 11.0, 15.0, 19.0, 23.0]);
}

// node test test_reduce_l1_default_axes_keepdims_example: an empty axes input reduces every axis
#[test]
fn onnx_lower_extra_reduce_l1_empty_axes_input_reduces_every_axis() {
    let (actual, _) = reduce_example!("ReduceL1", Vec::new(), Some(&[])).expect("lower ReduceL1");

    assert_close!("ReduceL1", actual, [78.0]);
}

// opset < 18 form: axes attribute, |x| summed over the middle axis
#[test]
fn onnx_lower_extra_reduce_l1_axes_attribute() {
    let attribute = vec![ints_attribute("axes", &[1]), int_attribute("keepdims", 0)];
    let (actual, _) = reduce_example!("ReduceL1", attribute, None).expect("lower ReduceL1");

    assert_close!("ReduceL1", actual, [4.0, 6.0, 12.0, 14.0, 20.0, 22.0]);
}

// Operators.md noop_with_empty_axes: the reduction is the identity, the abs step remains
#[test]
fn onnx_lower_extra_reduce_l1_noop_with_empty_axes_is_abs() {
    let attribute = vec![int_attribute("noop_with_empty_axes", 1)];
    let (actual, shape) =
        reduce!("ReduceL1", attribute, None, &[3], &[-2.0, 3.0, -0.5]).expect("lower ReduceL1");

    assert_close!("ReduceL1", actual, [2.0, 3.0, 0.5]);
    assert_eq!(shape, vec![3]);
}

#[test]
fn onnx_lower_extra_reduce_rejects_an_axis_out_of_range() {
    let outcome = reduce_example!("ReduceL1", Vec::new(), Some(&[3]));

    assert_rejected(&outcome, "ReduceL1", "axis 3");
}

// node test test_reduce_l1_empty_set: a 0-extent axis yields the seed, 0 for a sum
#[test]
fn onnx_lower_extra_reduce_over_an_empty_set_yields_the_seed() {
    let (actual, shape) =
        reduce!("ReduceL1", Vec::new(), Some(&[1]), &[2, 0, 4], &[]).expect("lower ReduceL1");

    assert_close!("ReduceL1", actual, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(shape, vec![2, 1, 4]);
}

#[test]
fn onnx_lower_extra_reduce_over_a_single_element_axis_is_not_the_seed() {
    let (actual, shape) = reduce!(
        "ReduceL1",
        Vec::new(),
        Some(&[1]),
        &[2, 1, 4],
        &[1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0]
    )
    .expect("lower ReduceL1");

    assert_close!("ReduceL1", actual, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_eq!(shape, vec![2, 1, 4]);
}

#[test]
fn onnx_lower_reduce_mean_over_an_empty_set_is_not_a_number() {
    let (actual, _) =
        reduce!("ReduceMean", Vec::new(), None, &[2, 0, 4], &[]).expect("lower ReduceMean");

    assert_eq!(actual.len(), 1);
    assert!(actual.iter().all(|value| value.is_nan()), "{actual:?}");
}

// node test test_reduce_l2_do_not_keepdims_example: axes = [2], keepdims = 0; sqrt(1+4), sqrt(9+16), ...
#[test]
fn onnx_lower_extra_reduce_l2_do_not_keepdims() {
    let (actual, shape) =
        reduce_example!("ReduceL2", vec![int_attribute("keepdims", 0)], Some(&[2]))
            .expect("lower ReduceL2");

    assert_close!(
        "ReduceL2",
        actual,
        [2.236_068, 5.0, 7.810_25, 10.630_146, 13.453_624, 16.278_821]
    );
    assert_eq!(shape, vec![3, 2]);
}

// node test test_reduce_l2_default_axes_keepdims_example: sqrt(650) = sum of squares 1..12
#[test]
fn onnx_lower_extra_reduce_l2_empty_axes_input_reduces_every_axis() {
    let (actual, _) = reduce_example!("ReduceL2", Vec::new(), Some(&[])).expect("lower ReduceL2");

    assert_close!("ReduceL2", actual, [25.495_098]);
}

// axes = [0, -2] reduce the two leading axes: sqrt(1+9+25+49+81+121) and sqrt(4+16+36+64+100+144)
#[test]
fn onnx_lower_extra_reduce_l2_negative_axis_over_the_leading_axes() {
    let (actual, _) =
        reduce_example!("ReduceL2", Vec::new(), Some(&[0, -2])).expect("lower ReduceL2");

    assert_close!("ReduceL2", actual, [16.911_535, 19.078_784]);
}

// noop_with_empty_axes: sqrt(x * x) = |x|
#[test]
fn onnx_lower_extra_reduce_l2_noop_with_empty_axes_is_abs() {
    let attribute = vec![int_attribute("noop_with_empty_axes", 1)];
    let (actual, _) =
        reduce!("ReduceL2", attribute, None, &[3], &[-2.0, 3.0, -0.5]).expect("lower ReduceL2");

    assert_close!("ReduceL2", actual, [2.0, 3.0, 0.5]);
}

// node test test_reduce_sum_square_do_not_keepdims_example: axes = [2], keepdims = 0
#[test]
fn onnx_lower_extra_reduce_sum_square_do_not_keepdims() {
    let attribute = vec![int_attribute("keepdims", 0)];
    let (actual, shape) =
        reduce_example!("ReduceSumSquare", attribute, Some(&[2])).expect("lower ReduceSumSquare");

    assert_close!(
        "ReduceSumSquare",
        actual,
        [5.0, 25.0, 61.0, 113.0, 181.0, 265.0]
    );
    assert_eq!(shape, vec![3, 2]);
}

// node test test_reduce_sum_square_keepdims_example: axes = [2], keepdims = 1
#[test]
fn onnx_lower_extra_reduce_sum_square_keepdims() {
    let (actual, _) =
        reduce_example!("ReduceSumSquare", Vec::new(), Some(&[2])).expect("lower ReduceSumSquare");

    assert_close!(
        "ReduceSumSquare",
        actual,
        [5.0, 25.0, 61.0, 113.0, 181.0, 265.0]
    );
}

// node test test_reduce_sum_square_default_axes_keepdims_example: 1^2 + ... + 12^2
#[test]
fn onnx_lower_extra_reduce_sum_square_empty_axes_input_reduces_every_axis() {
    let (actual, _) =
        reduce_example!("ReduceSumSquare", Vec::new(), Some(&[])).expect("lower ReduceSumSquare");

    assert_close!("ReduceSumSquare", actual, [650.0]);
}

// noop_with_empty_axes: the square of the input
#[test]
fn onnx_lower_extra_reduce_sum_square_noop_with_empty_axes_is_the_square() {
    let attribute = vec![int_attribute("noop_with_empty_axes", 1)];
    let (actual, _) = reduce!("ReduceSumSquare", attribute, None, &[3], &[-2.0, 3.0, -0.5])
        .expect("lower ReduceSumSquare");

    assert_close!("ReduceSumSquare", actual, [4.0, 9.0, 0.25]);
}

// node test test_reduce_log_sum_asc_axes pattern: axes = [2], keepdims = 0; ln of the pair sums 3, 7, ..., 23
#[test]
fn onnx_lower_extra_reduce_log_sum_do_not_keepdims() {
    let attribute = vec![int_attribute("keepdims", 0)];
    let (actual, shape) =
        reduce_example!("ReduceLogSum", attribute, Some(&[2])).expect("lower ReduceLogSum");

    assert_close!(
        "ReduceLogSum",
        actual,
        [
            1.098_612, 1.945_91, 2.397_895, 2.708_05, 2.944_439, 3.135_494
        ]
    );
    assert_eq!(shape, vec![3, 2]);
}

// node test test_reduce_log_sum_negative_axes pattern: axes = [-2], keepdims = 1; ln(1+3), ln(2+4), ...
#[test]
fn onnx_lower_extra_reduce_log_sum_negative_axis_keepdims() {
    let (actual, _) =
        reduce_example!("ReduceLogSum", Vec::new(), Some(&[-2])).expect("lower ReduceLogSum");

    assert_close!(
        "ReduceLogSum",
        actual,
        [
            1.386_294, 1.791_759, 2.484_907, 2.639_057, 2.995_732, 3.091_042
        ]
    );
}

// an empty axes input reduces every axis: ln(78)
#[test]
fn onnx_lower_extra_reduce_log_sum_empty_axes_input_reduces_every_axis() {
    let (actual, _) =
        reduce_example!("ReduceLogSum", Vec::new(), Some(&[])).expect("lower ReduceLogSum");

    assert_close!("ReduceLogSum", actual, [4.356_709]);
}

// noop_with_empty_axes: ReduceLogSum returns the Log of the input tensor
#[test]
fn onnx_lower_extra_reduce_log_sum_noop_with_empty_axes_is_the_log() {
    let attribute = vec![int_attribute("noop_with_empty_axes", 1)];
    let (actual, _) = reduce!("ReduceLogSum", attribute, None, &[3], &[1.0, 3.0, 5.0])
        .expect("lower ReduceLogSum");

    assert_close!("ReduceLogSum", actual, [0.0, 1.098_612, 1.609_438]);
}

// node test test_reduce_log_sum_exp_do_not_keepdims_example pattern: axes = [2], keepdims = 0; k + ln(1 + e^-1)
#[test]
fn onnx_lower_extra_reduce_log_sum_exp_do_not_keepdims() {
    let attribute = vec![int_attribute("keepdims", 0)];
    let (actual, shape) =
        reduce_example!("ReduceLogSumExp", attribute, Some(&[2])).expect("lower ReduceLogSumExp");

    assert_close!(
        "ReduceLogSumExp",
        actual,
        [
            2.313_262, 4.313_262, 6.313_262, 8.313_262, 10.313_262, 12.313_262
        ]
    );
    assert_eq!(shape, vec![3, 2]);
}

// negative axes pattern: axes = [-2], keepdims = 1; k + ln(1 + e^-2)
#[test]
fn onnx_lower_extra_reduce_log_sum_exp_negative_axis_keepdims() {
    let (actual, _) =
        reduce_example!("ReduceLogSumExp", Vec::new(), Some(&[-2])).expect("lower ReduceLogSumExp");

    assert_close!(
        "ReduceLogSumExp",
        actual,
        [
            3.126_928, 4.126_928, 7.126_928, 8.126_928, 11.126_928, 12.126_928
        ]
    );
}

// default axes pattern: an empty axes input reduces every axis, 12 + ln(sum e^(i - 12))
#[test]
fn onnx_lower_extra_reduce_log_sum_exp_empty_axes_input_reduces_every_axis() {
    let (actual, _) =
        reduce_example!("ReduceLogSumExp", Vec::new(), Some(&[])).expect("lower ReduceLogSumExp");

    assert_close!("ReduceLogSumExp", actual, [12.458_669]);
}

// exp(90) overflows the single-precision range; the max-shifted form stays finite: 90 + ln 2
#[test]
fn onnx_lower_extra_reduce_log_sum_exp_stays_finite_where_exp_overflows() {
    let (actual, _) = reduce!(
        "ReduceLogSumExp",
        Vec::new(),
        Some(&[0]),
        &[2],
        &[90.0, 90.0]
    )
    .expect("lower ReduceLogSumExp");

    assert_close!("ReduceLogSumExp", actual, [90.693_147]);
}

// noop_with_empty_axes: log(exp(x)) = x
#[test]
fn onnx_lower_extra_reduce_log_sum_exp_noop_with_empty_axes_is_the_input() {
    let attribute = vec![int_attribute("noop_with_empty_axes", 1)];
    let (actual, _) = reduce!("ReduceLogSumExp", attribute, None, &[3], &[-2.0, 3.0, -0.5])
        .expect("lower ReduceLogSumExp");

    assert_close!("ReduceLogSumExp", actual, [-2.0, 3.0, -0.5]);
}

fn variadic(
    op_type: &'static str,
    tensors: Vec<TensorProto<'static>>,
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    let names: Vec<&'static str> = tensors.iter().map(|tensor| tensor.name).collect();
    run(vec![node(op_type, &names, "y", Vec::new())], tensors)
}

const VARIADIC_FIRST: [ConstantLiteral; 3] = [3.0, 0.0, 2.0];
const VARIADIC_SECOND: [ConstantLiteral; 3] = [1.0, 3.0, 4.0];
const VARIADIC_THIRD: [ConstantLiteral; 3] = [2.0, 6.0, 6.0];

// node test test_sum_example: three inputs of one shape
#[test]
fn onnx_lower_extra_sum_of_three_inputs() {
    let (actual, shape) = variadic(
        "Sum",
        vec![
            float_tensor("a", &[3], &VARIADIC_FIRST),
            float_tensor("b", &[3], &VARIADIC_SECOND),
            float_tensor("c", &[3], &VARIADIC_THIRD),
        ],
    )
    .expect("lower Sum");

    assert_close!("Sum", actual, [6.0, 9.0, 12.0]);
    assert_eq!(shape, vec![3]);
}

// node test test_sum_two_inputs
#[test]
fn onnx_lower_extra_sum_of_two_inputs() {
    let (actual, _) = variadic(
        "Sum",
        vec![
            float_tensor("a", &[3], &VARIADIC_FIRST),
            float_tensor("b", &[3], &VARIADIC_SECOND),
        ],
    )
    .expect("lower Sum");

    assert_close!("Sum", actual, [4.0, 3.0, 6.0]);
}

// node test test_sum_one_input: the input unchanged
#[test]
fn onnx_lower_extra_sum_of_one_input_is_the_input() {
    let (actual, _) =
        variadic("Sum", vec![float_tensor("a", &[3], &VARIADIC_FIRST)]).expect("lower Sum");

    assert_close!("Sum", actual, VARIADIC_FIRST);
}

// multidirectional broadcast: [2, 3] + [3] + [2, 1]
#[test]
fn onnx_lower_extra_sum_broadcasts_multidirectionally() {
    let (actual, shape) = variadic(
        "Sum",
        vec![
            float_tensor("a", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            float_tensor("b", &[3], &[10.0, 20.0, 30.0]),
            float_tensor("c", &[2, 1], &[100.0, 200.0]),
        ],
    )
    .expect("lower Sum");

    assert_close!("Sum", actual, [111.0, 122.0, 133.0, 214.0, 225.0, 236.0]);
    assert_eq!(shape, vec![2, 3]);
}

#[test]
fn onnx_lower_extra_sum_rejects_shapes_that_do_not_broadcast() {
    let outcome = variadic(
        "Sum",
        vec![
            float_tensor("a", &[2], &[1.0, 2.0]),
            float_tensor("b", &[3], &VARIADIC_FIRST),
        ],
    );

    assert_rejected(&outcome, "Sum", "broadcast");
}

// node test test_mean_example: three inputs, (3+1+2)/3, (0+3+6)/3, (2+4+6)/3
#[test]
fn onnx_lower_extra_mean_of_three_inputs() {
    let (actual, shape) = variadic(
        "Mean",
        vec![
            float_tensor("a", &[3], &VARIADIC_FIRST),
            float_tensor("b", &[3], &VARIADIC_SECOND),
            float_tensor("c", &[3], &VARIADIC_THIRD),
        ],
    )
    .expect("lower Mean");

    assert_close!("Mean", actual, [2.0, 3.0, 4.0]);
    assert_eq!(shape, vec![3]);
}

// node test test_mean_two_inputs: (data_0 + data_1) / 2
#[test]
fn onnx_lower_extra_mean_of_two_inputs() {
    let (actual, _) = variadic(
        "Mean",
        vec![
            float_tensor("a", &[3], &VARIADIC_FIRST),
            float_tensor("b", &[3], &VARIADIC_SECOND),
        ],
    )
    .expect("lower Mean");

    assert_close!("Mean", actual, [2.0, 1.5, 3.0]);
}

// node test test_mean_one_input: the input unchanged
#[test]
fn onnx_lower_extra_mean_of_one_input_is_the_input() {
    let (actual, _) =
        variadic("Mean", vec![float_tensor("a", &[3], &VARIADIC_FIRST)]).expect("lower Mean");

    assert_close!("Mean", actual, VARIADIC_FIRST);
}

// multidirectional broadcast: ([2, 3] + [3]) / 2
#[test]
fn onnx_lower_extra_mean_broadcasts_multidirectionally() {
    let (actual, shape) = variadic(
        "Mean",
        vec![
            float_tensor("a", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            float_tensor("b", &[3], &[10.0, 20.0, 30.0]),
        ],
    )
    .expect("lower Mean");

    assert_close!("Mean", actual, [5.5, 11.0, 16.5, 7.0, 12.5, 18.0]);
    assert_eq!(shape, vec![2, 3]);
}

// node test test_max_example: three inputs of one shape
#[test]
fn onnx_lower_extra_max_of_three_inputs() -> Result<(), LowerError> {
    let (actual, shape) = variadic(
        "Max",
        vec![
            float_tensor("a", &[3], &[3.0, 2.0, 1.0]),
            float_tensor("b", &[3], &[1.0, 4.0, 4.0]),
            float_tensor("c", &[3], &[2.0, 5.0, 3.0]),
        ],
    )?;

    assert_close!("Max", actual, [3.0, 5.0, 4.0]);
    assert_eq!(shape, vec![3]);
    Ok(())
}

// node test test_max_two_inputs: the first two inputs only
#[test]
fn onnx_lower_extra_max_of_two_inputs() -> Result<(), LowerError> {
    let (actual, _) = variadic(
        "Max",
        vec![
            float_tensor("a", &[3], &[3.0, 2.0, 1.0]),
            float_tensor("b", &[3], &[1.0, 4.0, 4.0]),
        ],
    )?;

    assert_close!("Max", actual, [3.0, 4.0, 4.0]);
    Ok(())
}

// node test test_max_one_input: the input unchanged
#[test]
fn onnx_lower_extra_max_of_one_input_is_the_input() -> Result<(), LowerError> {
    let (actual, _) = variadic("Max", vec![float_tensor("a", &[3], &[3.0, 2.0, 1.0])])?;

    assert_close!("Max", actual, [3.0, 2.0, 1.0]);
    Ok(())
}

// multidirectional broadcast of [2, 3], [3] and [2, 1]
#[test]
fn onnx_lower_extra_max_of_three_inputs_broadcasts_multidirectionally() -> Result<(), LowerError> {
    let (actual, shape) = variadic(
        "Max",
        vec![
            float_tensor("a", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            float_tensor("b", &[3], &[3.0, 1.0, 5.0]),
            float_tensor("c", &[2, 1], &[2.0, 4.0]),
        ],
    )?;

    assert_close!("Max", actual, [3.0, 2.0, 5.0, 4.0, 5.0, 6.0]);
    assert_eq!(shape, vec![2, 3]);
    Ok(())
}

// node test test_min_example: three inputs of one shape
#[test]
fn onnx_lower_extra_min_of_three_inputs() -> Result<(), LowerError> {
    let (actual, shape) = variadic(
        "Min",
        vec![
            float_tensor("a", &[3], &[3.0, 2.0, 1.0]),
            float_tensor("b", &[3], &[1.0, 4.0, 4.0]),
            float_tensor("c", &[3], &[2.0, 5.0, 0.0]),
        ],
    )?;

    assert_close!("Min", actual, [1.0, 2.0, 0.0]);
    assert_eq!(shape, vec![3]);
    Ok(())
}

// node test test_min_two_inputs: the first two inputs only
#[test]
fn onnx_lower_extra_min_of_two_inputs() -> Result<(), LowerError> {
    let (actual, _) = variadic(
        "Min",
        vec![
            float_tensor("a", &[3], &[3.0, 2.0, 1.0]),
            float_tensor("b", &[3], &[1.0, 4.0, 4.0]),
        ],
    )?;

    assert_close!("Min", actual, [1.0, 2.0, 1.0]);
    Ok(())
}

// node test test_min_one_input: the input unchanged
#[test]
fn onnx_lower_extra_min_of_one_input_is_the_input() -> Result<(), LowerError> {
    let (actual, _) = variadic("Min", vec![float_tensor("a", &[3], &[3.0, 2.0, 1.0])])?;

    assert_close!("Min", actual, [3.0, 2.0, 1.0]);
    Ok(())
}

// multidirectional broadcast of [2, 3], [3] and [2, 1]
#[test]
fn onnx_lower_extra_min_of_three_inputs_broadcasts_multidirectionally() -> Result<(), LowerError> {
    let (actual, shape) = variadic(
        "Min",
        vec![
            float_tensor("a", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            float_tensor("b", &[3], &[3.0, 1.0, 5.0]),
            float_tensor("c", &[2, 1], &[2.0, 4.0]),
        ],
    )?;

    assert_close!("Min", actual, [1.0, 1.0, 2.0, 3.0, 1.0, 4.0]);
    assert_eq!(shape, vec![2, 3]);
    Ok(())
}

const HARDMAX_INPUT: [ConstantLiteral; 9] = [1.0, 5.0, 2.0, 4.0, 5.0, 0.0, 4.0, 1.0, 9.0];

fn hardmax(
    attribute: Vec<AttributeProto<'static>>,
    shape: &[i64],
    data: &[ConstantLiteral],
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    run(
        vec![node("Hardmax", &["x"], "y", attribute)],
        vec![float_tensor("x", shape, data)],
    )
}

// node test test_hardmax_example: one-hot at each row's maximum (default axis -1)
#[test]
fn onnx_lower_extra_hardmax_node_example() {
    let input = [
        3.0, 0.0, 1.0, 2.0, 2.0, 5.0, 1.0, 0.0, 0.0, 1.0, 3.0, 2.0, 0.0, 1.0, 2.0, 3.0,
    ];
    let (actual, shape) = hardmax(Vec::new(), &[4, 4], &input).expect("lower Hardmax");

    let expected = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    assert_close!("Hardmax", actual, expected);
    assert_eq!(shape, vec![4, 4]);
}

// node test test_hardmax_one_hot: ties resolve to the first occurrence
#[test]
fn onnx_lower_extra_hardmax_ties_pick_the_first_occurrence() {
    let (actual, _) = hardmax(Vec::new(), &[1, 4], &[3.0, 3.0, 3.0, 1.0]).expect("lower Hardmax");

    assert_close!("Hardmax", actual, [1.0, 0.0, 0.0, 0.0]);
}

// default axis -1: rows [1, 5, 2], [4, 5, 0], [4, 1, 9] peak at columns 1, 1, 2
#[test]
fn onnx_lower_extra_hardmax_default_axis_is_the_last() {
    let (actual, _) = hardmax(Vec::new(), &[3, 3], &HARDMAX_INPUT).expect("lower Hardmax");

    assert_close!(
        "Hardmax",
        actual,
        [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    );
}

// node test test_hardmax_axis_0: column 0 [1, 4, 4] ties at rows 1 and 2, column 1 [5, 5, 1] at rows 0 and 1
#[test]
fn onnx_lower_extra_hardmax_axis_zero_picks_per_column() {
    let (actual, _) =
        hardmax(vec![int_attribute("axis", 0)], &[3, 3], &HARDMAX_INPUT).expect("lower Hardmax");

    assert_close!(
        "Hardmax",
        actual,
        [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    );
}

// node test test_hardmax_negative_axis: axis = -2 is axis 0 of a rank-2 input
#[test]
fn onnx_lower_extra_hardmax_negative_axis() {
    let (actual, _) =
        hardmax(vec![int_attribute("axis", -2)], &[3, 3], &HARDMAX_INPUT).expect("lower Hardmax");

    assert_close!(
        "Hardmax",
        actual,
        [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    );
}

// rank 3, axis = 1: the middle axis picks per (batch, column)
#[test]
fn onnx_lower_extra_hardmax_middle_axis_of_rank_three() {
    let input = [1.0, 2.0, 3.0, 4.0, 8.0, 7.0, 6.0, 5.0];
    let (actual, shape) =
        hardmax(vec![int_attribute("axis", 1)], &[2, 2, 2], &input).expect("lower Hardmax");

    assert_close!("Hardmax", actual, [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]);
    assert_eq!(shape, vec![2, 2, 2]);
}

#[test]
fn onnx_lower_extra_hardmax_rejects_an_axis_out_of_range() {
    let outcome = hardmax(vec![int_attribute("axis", 3)], &[3, 3], &HARDMAX_INPUT);

    assert_rejected(&outcome, "Hardmax", "axis 3");
}

fn argmax(
    attribute: Vec<AttributeProto<'static>>,
    shape: &[i64],
    data: &[ConstantLiteral],
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    run(
        vec![node("ArgMax", &["x"], "y", attribute)],
        vec![float_tensor("x", shape, data)],
    )
}

const ARGMAX_TIED_ROWS: [ConstantLiteral; 4] = [2.0, 2.0, 3.0, 10.0];

// node test test_argmax_default_axis_example: axis 0, keepdims 1 on [[2, 1], [3, 10]]
#[test]
fn onnx_lower_extra_argmax_node_default_axis_example() {
    let outcome = argmax(Vec::new(), &[2, 2], &[2.0, 1.0, 3.0, 10.0]).expect("lower ArgMax");

    assert_close!("ArgMax", outcome, [1.0, 1.0], vec![1, 2]);
}

// node test test_argmax_keepdims_example: axis 1 keeps the reduced axis as size 1
#[test]
fn onnx_lower_extra_argmax_node_keepdims_example() {
    let attribute = vec![int_attribute("axis", 1)];
    let outcome = argmax(attribute, &[2, 2], &[2.0, 1.0, 3.0, 10.0]).expect("lower ArgMax");

    assert_close!("ArgMax", outcome, [0.0, 1.0], vec![2, 1]);
}

// node test test_argmax_no_keepdims_example: keepdims = 0 drops the axis
#[test]
fn onnx_lower_extra_argmax_node_no_keepdims_example() {
    let attribute = vec![int_attribute("axis", 1), int_attribute("keepdims", 0)];
    let outcome = argmax(attribute, &[2, 2], &[2.0, 1.0, 3.0, 10.0]).expect("lower ArgMax");

    assert_close!("ArgMax", outcome, [0.0, 1.0], vec![2]);
}

// node test test_argmax_negative_axis_keepdims_example: axis = -1 is axis 1 of a rank-2 input
#[test]
fn onnx_lower_extra_argmax_node_negative_axis() {
    let attribute = vec![int_attribute("axis", -1)];
    let outcome = argmax(attribute, &[2, 2], &[2.0, 1.0, 3.0, 10.0]).expect("lower ArgMax");

    assert_close!("ArgMax", outcome, [0.0, 1.0], vec![2, 1]);
}

// the row [2, 2] ties at columns 0 and 1: the first is the default
#[test]
fn onnx_lower_extra_argmax_ties_pick_the_first_index() {
    let attribute = vec![int_attribute("axis", 1)];
    let outcome = argmax(attribute, &[2, 2], &ARGMAX_TIED_ROWS).expect("lower ArgMax");

    assert_close!("ArgMax", outcome, [0.0, 1.0], vec![2, 1]);
}

// node test test_argmax_keepdims_example_select_last_index: the same ties resolve to the last
#[test]
fn onnx_lower_extra_argmax_select_last_index_picks_the_last_tie() {
    let attribute = vec![
        int_attribute("axis", 1),
        int_attribute("select_last_index", 1),
    ];
    let outcome = argmax(attribute, &[2, 2], &ARGMAX_TIED_ROWS).expect("lower ArgMax");

    assert_close!("ArgMax", outcome, [1.0, 1.0], vec![2, 1]);
}

// first and last index differ exactly where the maximum repeats
#[test]
fn onnx_lower_extra_argmax_first_and_last_index_differ_on_a_tie() {
    let data = [4.0, 9.0, 1.0, 9.0];
    let first = argmax(Vec::new(), &[4], &data).expect("lower ArgMax");
    let last =
        argmax(vec![int_attribute("select_last_index", 1)], &[4], &data).expect("lower ArgMax");

    assert_eq!((first.0[0], last.0[0]), (1.0, 3.0));
}

// rank 3, axis = 1: the middle axis picks per (batch, column)
#[test]
fn onnx_lower_extra_argmax_middle_axis_of_rank_three() {
    let attribute = vec![int_attribute("axis", 1), int_attribute("keepdims", 0)];
    let input = [1.0, 2.0, 3.0, 4.0, 8.0, 7.0, 6.0, 5.0];
    let outcome = argmax(attribute, &[2, 2, 2], &input).expect("lower ArgMax");

    assert_close!("ArgMax", outcome, [1.0, 1.0, 0.0, 0.0], vec![2, 2]);
}

#[test]
fn onnx_lower_extra_argmax_rejects_an_axis_out_of_range() {
    let outcome = argmax(vec![int_attribute("axis", 3)], &[2, 2], &ARGMAX_TIED_ROWS);

    assert_rejected(&outcome, "ArgMax", "axis 3");
}

#[test]
fn onnx_lower_extra_argmax_rejects_an_empty_axis() {
    let outcome = argmax(Vec::new(), &[0, 2], &[]);

    assert_rejected(&outcome, "ArgMax", "axis 0 has extent 0");
}

// a NaN never equals the maximum, so the position is among the non-NaN entries
#[test]
fn onnx_lower_extra_argmax_nan_is_never_the_position() {
    let data = [1.0, ConstantLiteral::NAN, 5.0, 2.0];
    let (actual, _) = argmax(Vec::new(), &[4], &data).expect("lower ArgMax");

    assert_close!("ArgMax", actual, [2.0]);
}

fn argmin(
    attribute: Vec<AttributeProto<'static>>,
    shape: &[i64],
    data: &[ConstantLiteral],
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    run(
        vec![node("ArgMin", &["x"], "y", attribute)],
        vec![float_tensor("x", shape, data)],
    )
}

const ARGMIN_TIED_ROWS: [ConstantLiteral; 4] = [2.0, 2.0, 3.0, 10.0];

// node test test_argmin_default_axis_example: axis 0, keepdims 1 on [[2, 1], [3, 10]]
#[test]
fn onnx_lower_extra_argmin_node_default_axis_example() {
    let outcome = argmin(Vec::new(), &[2, 2], &[2.0, 1.0, 3.0, 10.0]).expect("lower ArgMin");

    assert_close!("ArgMin", outcome, [0.0, 0.0], vec![1, 2]);
}

// node test test_argmin_keepdims_example: axis 1 keeps the reduced axis as size 1
#[test]
fn onnx_lower_extra_argmin_node_keepdims_example() {
    let attribute = vec![int_attribute("axis", 1)];
    let outcome = argmin(attribute, &[2, 2], &[2.0, 1.0, 3.0, 10.0]).expect("lower ArgMin");

    assert_close!("ArgMin", outcome, [1.0, 0.0], vec![2, 1]);
}

// node test test_argmin_no_keepdims_example: keepdims = 0 drops the axis
#[test]
fn onnx_lower_extra_argmin_node_no_keepdims_example() {
    let attribute = vec![int_attribute("axis", 1), int_attribute("keepdims", 0)];
    let outcome = argmin(attribute, &[2, 2], &[2.0, 1.0, 3.0, 10.0]).expect("lower ArgMin");

    assert_close!("ArgMin", outcome, [1.0, 0.0], vec![2]);
}

// node test test_argmin_negative_axis_keepdims_example: axis = -1 is axis 1 of a rank-2 input
#[test]
fn onnx_lower_extra_argmin_node_negative_axis() {
    let attribute = vec![int_attribute("axis", -1)];
    let outcome = argmin(attribute, &[2, 2], &[2.0, 1.0, 3.0, 10.0]).expect("lower ArgMin");

    assert_close!("ArgMin", outcome, [1.0, 0.0], vec![2, 1]);
}

// the row [2, 2] ties at columns 0 and 1: the first is the default
#[test]
fn onnx_lower_extra_argmin_ties_pick_the_first_index() {
    let attribute = vec![int_attribute("axis", 1)];
    let outcome = argmin(attribute, &[2, 2], &ARGMIN_TIED_ROWS).expect("lower ArgMin");

    assert_close!("ArgMin", outcome, [0.0, 0.0], vec![2, 1]);
}

// node test test_argmin_keepdims_example_select_last_index: the same ties resolve to the last
#[test]
fn onnx_lower_extra_argmin_select_last_index_picks_the_last_tie() {
    let attribute = vec![
        int_attribute("axis", 1),
        int_attribute("select_last_index", 1),
    ];
    let outcome = argmin(attribute, &[2, 2], &ARGMIN_TIED_ROWS).expect("lower ArgMin");

    assert_close!("ArgMin", outcome, [1.0, 0.0], vec![2, 1]);
}

// first and last index differ exactly where the minimum repeats
#[test]
fn onnx_lower_extra_argmin_first_and_last_index_differ_on_a_tie() {
    let data = [4.0, 1.0, 9.0, 1.0];
    let first = argmin(Vec::new(), &[4], &data).expect("lower ArgMin");
    let last =
        argmin(vec![int_attribute("select_last_index", 1)], &[4], &data).expect("lower ArgMin");

    assert_eq!((first.0[0], last.0[0]), (1.0, 3.0));
}

// rank 3, axis = 1: the middle axis picks per (batch, column)
#[test]
fn onnx_lower_extra_argmin_middle_axis_of_rank_three() {
    let attribute = vec![int_attribute("axis", 1), int_attribute("keepdims", 0)];
    let input = [1.0, 2.0, 3.0, 4.0, 8.0, 7.0, 6.0, 5.0];
    let outcome = argmin(attribute, &[2, 2, 2], &input).expect("lower ArgMin");

    assert_close!("ArgMin", outcome, [0.0, 0.0, 1.0, 1.0], vec![2, 2]);
}

#[test]
fn onnx_lower_extra_argmin_rejects_an_axis_out_of_range() {
    let outcome = argmin(vec![int_attribute("axis", 3)], &[2, 2], &ARGMIN_TIED_ROWS);

    assert_rejected(&outcome, "ArgMin", "axis 3");
}

#[test]
fn onnx_lower_extra_argmin_rejects_an_empty_axis() {
    let outcome = argmin(Vec::new(), &[0, 2], &[]);

    assert_rejected(&outcome, "ArgMin", "axis 0 has extent 0");
}

// a NaN never equals the minimum, so the position is among the non-NaN entries
#[test]
fn onnx_lower_extra_argmin_nan_is_never_the_position() {
    let data = [5.0, ConstantLiteral::NAN, 2.0, 7.0];
    let (actual, _) = argmin(Vec::new(), &[4], &data).expect("lower ArgMin");

    assert_close!("ArgMin", actual, [2.0]);
}

macro_rules! single_input {
    ($op_type:expr, $attribute:expr, $shape:expr, $data:expr) => {
        run(
            vec![node($op_type, &["x"], "y", $attribute)],
            vec![float_tensor("x", $shape, $data)],
        )
    };
}

// node test test_globalaveragepool_precomputed: the mean of 1..9 is 5
#[test]
fn onnx_lower_extra_global_average_pool_node_precomputed() {
    let input = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let (actual, _) = single_input!("GlobalAveragePool", Vec::new(), &[1, 1, 3, 3], &input)
        .expect("lower GlobalAveragePool");

    assert_close!("GlobalAveragePool", actual, [5.0]);
}

// two channels over a 2x2 plane: [1, 2, 3, 4] and [10, 20, 30, 40]
#[test]
fn onnx_lower_extra_global_average_pool_means_each_channel() {
    let input = [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
    let (actual, _) = single_input!("GlobalAveragePool", Vec::new(), &[1, 2, 2, 2], &input)
        .expect("lower GlobalAveragePool");

    assert_close!("GlobalAveragePool", actual, [2.5, 25.0]);
}

// rank 3 has one spatial axis: batch of one, channels [1, 2, 3] and [5, 5, 5]
#[test]
fn onnx_lower_extra_global_average_pool_over_one_spatial_axis() {
    let input = [1.0, 2.0, 3.0, 5.0, 5.0, 5.0];
    let (actual, _) = single_input!("GlobalAveragePool", Vec::new(), &[1, 2, 3], &input)
        .expect("lower GlobalAveragePool");

    assert_close!("GlobalAveragePool", actual, [2.0, 5.0]);
}

#[test]
fn onnx_lower_extra_global_average_pool_rejects_rank_two() {
    let outcome = single_input!(
        "GlobalAveragePool",
        Vec::new(),
        &[2, 3],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );

    assert_rejected(&outcome, "GlobalAveragePool", "needs rank >= 3");
}

// node test test_globalmaxpool_precomputed: the maximum of 1..9 is 9
#[test]
fn onnx_lower_extra_global_max_pool_node_precomputed() {
    let input = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let (actual, _) = single_input!("GlobalMaxPool", Vec::new(), &[1, 1, 3, 3], &input)
        .expect("lower GlobalMaxPool");

    assert_close!("GlobalMaxPool", actual, [9.0]);
}

// an all-negative plane keeps its largest element, not the zero a zero-initialised max would give
#[test]
fn onnx_lower_extra_global_max_pool_keeps_negative_maxima() {
    let input = [-3.0, -1.0, -2.0, -5.0, 4.0, -9.0, 2.0, 2.0];
    let (actual, _) = single_input!("GlobalMaxPool", Vec::new(), &[1, 2, 2, 2], &input)
        .expect("lower GlobalMaxPool");

    assert_close!("GlobalMaxPool", actual, [-1.0, 4.0]);
}

// two batches, one channel each, over a single spatial axis
#[test]
fn onnx_lower_extra_global_max_pool_per_batch_and_channel() {
    let input = [1.0, 7.0, 3.0, 9.0, 2.0, 8.0];
    let (actual, _) = single_input!("GlobalMaxPool", Vec::new(), &[2, 1, 3], &input)
        .expect("lower GlobalMaxPool");

    assert_close!("GlobalMaxPool", actual, [7.0, 9.0]);
}

#[test]
fn onnx_lower_extra_global_max_pool_rejects_rank_two() {
    let outcome = single_input!("GlobalMaxPool", Vec::new(), &[2, 2], &[1.0, 2.0, 3.0, 4.0]);

    assert_rejected(&outcome, "GlobalMaxPool", "needs rank >= 3");
}

// channels [3, 4, 0, 0] and [1, -2, 2, 0]: the default p = 2 norms are 5 and 3
#[test]
fn onnx_lower_extra_global_lp_pool_default_is_the_l2_norm() {
    let input = [3.0, 4.0, 0.0, 0.0, 1.0, -2.0, 2.0, 0.0];
    let (actual, _) = single_input!("GlobalLpPool", Vec::new(), &[1, 2, 2, 2], &input)
        .expect("lower GlobalLpPool");

    assert_close!("GlobalLpPool", actual, [5.0, 3.0]);
}

// p = 1 sums magnitudes: 3 + 4 = 7 and 1 + 2 + 2 = 5
#[test]
fn onnx_lower_extra_global_lp_pool_p_one_sums_magnitudes() {
    let input = [3.0, 4.0, 0.0, 0.0, 1.0, -2.0, 2.0, 0.0];
    let (actual, _) = single_input!(
        "GlobalLpPool",
        vec![int_attribute("p", 1)],
        &[1, 2, 2, 2],
        &input
    )
    .expect("lower GlobalLpPool");

    assert_close!("GlobalLpPool", actual, [7.0, 5.0]);
}

// p = 3: (27 + 64)^(1/3) = 4.4979414 and (1 + 8 + 8)^(1/3) = 2.5712816
#[test]
fn onnx_lower_extra_global_lp_pool_p_three_takes_a_cube_root() {
    let input = [3.0, 4.0, 0.0, 0.0, 1.0, -2.0, 2.0, 0.0];
    let (actual, _) = single_input!(
        "GlobalLpPool",
        vec![int_attribute("p", 3)],
        &[1, 2, 2, 2],
        &input
    )
    .expect("lower GlobalLpPool");

    assert_close!("GlobalLpPool", actual, [4.497_941_4, 2.571_281_6]);
}

#[test]
fn onnx_lower_extra_global_lp_pool_rejects_p_zero() {
    let outcome = single_input!(
        "GlobalLpPool",
        vec![int_attribute("p", 0)],
        &[1, 1, 2, 2],
        &[1.0, 2.0, 3.0, 4.0]
    );

    assert_rejected(&outcome, "GlobalLpPool", "p = 0");
}

// node test test_lppool_2d_dilations: 2x2 kernel, dilation 2, stride 1, p = 2 over 1..16
#[test]
fn onnx_lower_extra_lp_pool_node_dilations() {
    let input = [
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
    ];
    let attribute = vec![
        ints_attribute("dilations", &[2, 2]),
        ints_attribute("kernel_shape", &[2, 2]),
        int_attribute("p", 2),
        ints_attribute("strides", &[1, 1]),
    ];
    let (actual, shape) =
        single_input!("LpPool", attribute, &[1, 1, 4, 4], &input).expect("lower LpPool");

    assert_close!(
        "LpPool",
        actual,
        [14.560_22, 16.248_08, 21.633_31, 23.494_68]
    );
    assert_eq!(shape, vec![1, 1, 2, 2]);
}

// kernel 2 with pads [1, 1, 1, 1] over [[3, 4], [0, 12]]: zero padding adds nothing to a window's sum
#[test]
fn onnx_lower_extra_lp_pool_padding_contributes_zero() {
    let attribute = vec![
        ints_attribute("kernel_shape", &[2, 2]),
        ints_attribute("pads", &[1, 1, 1, 1]),
    ];
    let (actual, shape) = single_input!("LpPool", attribute, &[1, 1, 2, 2], &[3.0, 4.0, 0.0, 12.0])
        .expect("lower LpPool");

    assert_close!(
        "LpPool",
        actual,
        [3.0, 5.0, 4.0, 3.0, 13.0, 12.649_111, 0.0, 12.0, 12.0]
    );
    assert_eq!(shape, vec![1, 1, 3, 3]);
}

// p = 1 with stride 2 over 1..16: the window sums are 14, 22, 46 and 54
#[test]
fn onnx_lower_extra_lp_pool_p_one_with_strides_sums_each_window() {
    let input = [
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
    ];
    let attribute = vec![
        ints_attribute("kernel_shape", &[2, 2]),
        int_attribute("p", 1),
        ints_attribute("strides", &[2, 2]),
    ];
    let (actual, _) =
        single_input!("LpPool", attribute, &[1, 1, 4, 4], &input).expect("lower LpPool");

    assert_close!("LpPool", actual, [14.0, 22.0, 46.0, 54.0]);
}

macro_rules! node_values {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        let tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
        let values = decode_numeric_tensor(&tensor).expect("fixture decodes");
        (tensor.dims.clone(), values)
    }};
}

// node test test_lppool_1d_default: rank-3 [1, 3, 32] input, kernel 2, p = 3
#[test]
fn onnx_lower_extra_lp_pool_1d_takes_the_cube_norm_of_each_window() {
    let (dims, input) = node_values!("test_lppool_1d_default", "input_0");
    let (_, expected) = node_values!("test_lppool_1d_default", "output_0");
    let attribute = vec![ints_attribute("kernel_shape", &[2]), int_attribute("p", 3)];
    let (actual, shape) = single_input!("LpPool", attribute, &dims, &input).expect("lower LpPool");

    assert_close!("LpPool", actual, expected);
    assert_eq!(shape, vec![1, 3, 31]);
}

// node test test_lppool_3d_default: rank-5 [1, 3, 32, 32, 32] input, kernel 2x2x2, p = 3
#[test]
fn onnx_lower_extra_lp_pool_3d_takes_the_cube_norm_of_each_window() {
    let (dims, input) = node_values!("test_lppool_3d_default", "input_0");
    let (_, expected) = node_values!("test_lppool_3d_default", "output_0");
    let attribute = vec![
        ints_attribute("kernel_shape", &[2, 2, 2]),
        int_attribute("p", 3),
    ];
    let (actual, shape) = single_input!("LpPool", attribute, &dims, &input).expect("lower LpPool");

    assert_close!("LpPool", actual, expected);
    assert_eq!(shape, vec![1, 3, 31, 31, 31]);
}

#[test]
fn onnx_lower_extra_lp_pool_over_four_spatial_axes_is_refused_by_rank() {
    let attribute = vec![ints_attribute("kernel_shape", &[1, 1, 1, 1])];
    let outcome = single_input!("LpPool", attribute, &[1, 1, 1, 1, 1, 2], &[1.0, 2.0]);

    assert_rejected(&outcome, "LpPool", "spatial rank 4");
}

fn average_pool_attributes(count_include_pad: i64, ceil_mode: i64) -> Vec<AttributeProto<'static>> {
    vec![
        int_attribute("ceil_mode", ceil_mode),
        int_attribute("count_include_pad", count_include_pad),
        ints_attribute("pads", &[0, 1, 0, 1]),
        ints_attribute("strides", &[1, 2]),
    ]
}

// width 6, kernel 3, stride 2, pads 1/1, ceil_mode: the last window reads
// pad(7) and one overhang cell; the declared pad counts, the overhang does not
#[test]
fn onnx_lower_extra_average_pool_counts_declared_pads_but_not_the_ceil_overhang() {
    let mut attribute = average_pool_attributes(1, 1);
    attribute.push(ints_attribute("kernel_shape", &[1, 3]));
    let input = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let (actual, shape) =
        single_input!("AveragePool", attribute, &[1, 1, 1, 6], &input).expect("lower AveragePool");

    assert_close!("AveragePool", actual, [1.0, 3.0, 5.0, 3.0]);
    assert_eq!(shape, vec![1, 1, 1, 4]);
}

// same window with count_include_pad = 0: only real input cells divide
#[test]
fn onnx_lower_extra_average_pool_without_count_include_pad_divides_by_input_cells() {
    let mut attribute = average_pool_attributes(0, 1);
    attribute.push(ints_attribute("kernel_shape", &[1, 3]));
    let input = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let (actual, _) =
        single_input!("AveragePool", attribute, &[1, 1, 1, 6], &input).expect("lower AveragePool");

    assert_close!("AveragePool", actual, [1.5, 3.0, 5.0, 6.0]);
}

// the rank-5 shape of node test
// test_averagepool_3d_dilations_large_count_include_pad_is_1_ceil_mode_is_True:
// the last w window (taps 4, 6, 8 over 8 cells) overhangs by one tap, so it
// averages 5 and 7 over 2 counted taps, not the 3-tap kernel
#[test]
fn onnx_lower_extra_average_pool_3d_ceil_overhang_is_not_counted() {
    let attribute = vec![
        int_attribute("ceil_mode", 1),
        int_attribute("count_include_pad", 1),
        ints_attribute("dilations", &[2, 2, 2]),
        ints_attribute("kernel_shape", &[1, 1, 3]),
        ints_attribute("strides", &[1, 1, 2]),
    ];
    let input = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let (actual, shape) = single_input!("AveragePool", attribute, &[1, 1, 1, 1, 8], &input)
        .expect("lower AveragePool");

    assert_close!("AveragePool", actual, [3.0, 5.0, 6.0]);
    assert_eq!(shape, vec![1, 1, 1, 1, 3]);
}

// test_maxpool_1d_default: rank-3 [1, 3, 32] input, kernel 2, one spatial axis
#[test]
fn onnx_lower_extra_max_pool_1d_takes_the_window_maximum() {
    let (dims, input) = node_values!("test_maxpool_1d_default", "input_0");
    let (expected_dims, expected) = node_values!("test_maxpool_1d_default", "output_0");
    let attribute = vec![ints_attribute("kernel_shape", &[2])];
    let (actual, shape) =
        single_input!("MaxPool", attribute, &dims, &input).expect("lower MaxPool");

    assert_close!("MaxPool", actual, expected);
    assert_eq!(shape, vec![1, 3, 31]);
    assert_eq!(expected_dims, vec![1, 3, 31]);
}

// test_averagepool_1d_default: rank-3 [1, 3, 32] input, kernel 2, no padding
#[test]
fn onnx_lower_extra_average_pool_1d_averages_each_window() {
    let (dims, input) = node_values!("test_averagepool_1d_default", "input_0");
    let (_, expected) = node_values!("test_averagepool_1d_default", "output_0");
    let attribute = vec![ints_attribute("kernel_shape", &[2])];
    let (actual, shape) =
        single_input!("AveragePool", attribute, &dims, &input).expect("lower AveragePool");

    assert_close!("AveragePool", actual, expected);
    assert_eq!(shape, vec![1, 3, 31]);
}

// the spatial rank is outside 1..=3: a rank-6 input has four spatial axes
#[test]
fn onnx_lower_extra_pool_over_four_spatial_axes_is_refused_by_rank() {
    let attribute = vec![ints_attribute("kernel_shape", &[1, 1, 1, 1])];
    let outcome = single_input!("MaxPool", attribute, &[1, 1, 1, 1, 1, 2], &[1.0, 2.0]);

    assert_rejected(&outcome, "MaxPool", "spatial rank 4");
}

macro_rules! lrn_input {
    () => {
        [1.0, -2.0, 3.0, 0.5, -1.0, 2.0, 4.0, -3.0]
    };
}

macro_rules! lrn_size_three_window_expected {
    () => {
        [
            0.577_350_3,
            -1.284_322_6,
            1.703_885_5,
            0.297_482_1,
            -0.466_252_4,
            1.096_817,
            2.079_501,
            -1.651_445_6,
        ]
    };
}

// four channels of two positions: size 3 sums [c - 1, c + 1] clipped, alpha 0.3, beta 0.5, bias 2
#[test]
fn onnx_lower_extra_lrn_size_three_window() {
    let attribute = vec![
        float_attribute("alpha", 0.3),
        float_attribute("beta", 0.5),
        float_attribute("bias", 2.0),
        int_attribute("size", 3),
    ];
    let (actual, shape) =
        single_input!("LRN", attribute, &[1, 4, 1, 2], &lrn_input!()).expect("lower LRN");

    assert_close!("LRN", actual, lrn_size_three_window_expected!());
    assert_eq!(shape, vec![1, 4, 1, 2]);
}

macro_rules! lrn_even_size_window_looks_forward_expected {
    () => {
        [
            0.534_522_5,
            -1.231_498_1,
            1.603_567_5,
            0.307_874_5,
            -0.468_807_2,
            1.006_309_2,
            1.906_925_2,
            -1.639_075,
        ]
    };
}

// an even size is asymmetric: size 2 sums [c, c + 1] (floor(1 / 2) = 0 before, ceil(1 / 2) = 1 after)
#[test]
fn onnx_lower_extra_lrn_even_size_window_looks_forward() {
    let attribute = vec![
        float_attribute("alpha", 0.3),
        float_attribute("beta", 0.5),
        float_attribute("bias", 2.0),
        int_attribute("size", 2),
    ];
    let (actual, _) =
        single_input!("LRN", attribute, &[1, 4, 1, 2], &lrn_input!()).expect("lower LRN");

    assert_close!(
        "LRN",
        actual,
        lrn_even_size_window_looks_forward_expected!()
    );
}

macro_rules! lrn_defaults_follow_the_spec_expected {
    () => {
        [
            0.999_750_1,
            -1.999_787_5,
            2.999_175_3,
            0.499_896_9,
            -0.999_350_5,
            1.999_337_8,
            3.998_300_8,
            -2.999_025_4,
        ]
    };
}

// node test test_lrn_default: only size is given, so alpha = 1e-4, beta = 0.75, bias = 1
#[test]
fn onnx_lower_extra_lrn_defaults_follow_the_spec() {
    let (actual, _) = single_input!(
        "LRN",
        vec![int_attribute("size", 3)],
        &[1, 4, 1, 2],
        &lrn_input!()
    )
    .expect("lower LRN");

    assert_close!("LRN", actual, lrn_defaults_follow_the_spec_expected!());
}

#[test]
fn onnx_lower_extra_lrn_rejects_a_missing_size() {
    let outcome = single_input!("LRN", Vec::new(), &[1, 4, 1, 2], &lrn_input!());

    assert_rejected(&outcome, "LRN", "requires a size attribute");
}

macro_rules! instance_norm {
    ($attribute:expr, $shape:expr, $input:expr, $scale:expr, $bias:expr) => {
        run(
            vec![node(
                "InstanceNormalization",
                &["x", "scale", "bias"],
                "y",
                $attribute,
            )],
            vec![
                float_tensor("x", $shape, $input),
                float_tensor("scale", &[($scale).len() as i64], $scale),
                float_tensor("bias", &[($bias).len() as i64], $bias),
            ],
        )
    };
}

// node test test_instancenorm_example: channel 0 of [-1, 0, 1] and channel 1 of [2, 3, 4]
#[test]
fn onnx_lower_extra_instance_normalization_node_example() {
    let input = [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0];
    let (actual, shape) =
        instance_norm!(Vec::new(), &[1, 2, 1, 3], &input, &[1.0, 1.5], &[0.0, 1.0])
            .expect("lower InstanceNormalization");

    assert_close!(
        "InstanceNormalization",
        actual,
        [-1.224_736, 0.0, 1.224_736, -0.837_103_5, 1.0, 2.837_103]
    );
    assert_eq!(shape, vec![1, 2, 1, 3]);
}

// epsilon = 1: [1, 3] has mean 2 and variance 1, so (x - 2) / sqrt(2) * 2 + 1
#[test]
fn onnx_lower_extra_instance_normalization_honours_epsilon() {
    let attribute = vec![float_attribute("epsilon", 1.0)];
    let (actual, _) = instance_norm!(attribute, &[1, 1, 1, 2], &[1.0, 3.0], &[2.0], &[1.0])
        .expect("lower InstanceNormalization");

    assert_close!("InstanceNormalization", actual, [-0.414_213_6, 2.414_213_6]);
}

// statistics are per (batch, channel): the two batches normalize independently to the same values
#[test]
fn onnx_lower_extra_instance_normalization_is_per_batch() {
    let input = [1.0, 3.0, 10.0, 30.0];
    let (actual, _) = instance_norm!(
        vec![float_attribute("epsilon", 0.0)],
        &[2, 1, 1, 2],
        &input,
        &[1.0],
        &[0.0]
    )
    .expect("lower InstanceNormalization");

    assert_close!("InstanceNormalization", actual, [-1.0, 1.0, -1.0, 1.0]);
}

#[test]
fn onnx_lower_extra_instance_normalization_rejects_a_scale_that_is_not_per_channel() {
    let outcome = instance_norm!(
        Vec::new(),
        &[1, 2, 1, 2],
        &[1.0, 2.0, 3.0, 4.0],
        &[1.0],
        &[0.0, 0.0]
    );

    assert_rejected(
        &outcome,
        "InstanceNormalization",
        "not the channel count [2]",
    );
}

macro_rules! mean_variance_normalization_node_example_input {
    () => {
        [
            0.843_968_3,
            0.566_514_4,
            0.058_367_35,
            0.029_163_67,
            0.129_642_7,
            0.506_019_7,
            0.795_383,
            0.941_134_6,
            0.954_657_3,
            0.177_309_4,
            0.461_920_9,
            0.264_804_5,
            0.674_684_2,
            0.016_652_57,
            0.624_730_8,
            0.924_084_4,
            0.972_234_1,
            0.119_657,
            0.413_561_6,
            0.912_937_3,
            0.593_300_8,
            0.819_299_3,
            0.786_260_4,
            0.117_998,
            0.692_484_4,
            0.541_194_1,
            0.075_132_23,
        ]
    };
}

macro_rules! mean_variance_normalization_node_example_expected {
    () => {
        [
            1.354_642,
            0.330_535,
            -1.545_081,
            -1.210_676,
            -0.892_595_2,
            0.298_881_4,
            0.380_830_9,
            0.818_087_9,
            0.858_656_3,
            -1.106_055,
            -0.055_528_77,
            -0.783_103_3,
            0.832_813_6,
            -1.250_282,
            0.674_678_6,
            0.766_937_2,
            0.911_386_9,
            -1.646_358,
            -0.234_027_6,
            1.609_213,
            0.429_405_9,
            1.290_614,
            1.186_024,
            -0.929_458_3,
            0.072_133_4,
            -0.381_74,
            -1.779_933,
        ]
    };
}

// node test test_mvn: [3, 3, 3, 1] with the default axes [0, 2, 3], one mean and variance per channel
#[test]
fn onnx_lower_extra_mean_variance_normalization_node_example() {
    let input = mean_variance_normalization_node_example_input!();
    let (actual, shape) = single_input!(
        "MeanVarianceNormalization",
        Vec::new(),
        &[3, 3, 3, 1],
        &input
    )
    .expect("lower MeanVarianceNormalization");

    assert_close!(
        "MeanVarianceNormalization",
        actual,
        mean_variance_normalization_node_example_expected!()
    );
    assert_eq!(shape, vec![3, 3, 3, 1]);
}

// axes = [1] on [[1, 2], [3, 6]]: each row has variance (0.5)^2 or (1.5)^2, so both rows normalize to [-1, 1]
#[test]
fn onnx_lower_extra_mean_variance_normalization_over_one_axis() {
    let (actual, _) = single_input!(
        "MeanVarianceNormalization",
        vec![ints_attribute("axes", &[1])],
        &[2, 2],
        &[1.0, 2.0, 3.0, 6.0]
    )
    .expect("lower MeanVarianceNormalization");

    assert_close!("MeanVarianceNormalization", actual, [-1.0, 1.0, -1.0, 1.0]);
}

// a negative axis counts from the back: axes = [-2] on the same input normalizes each column, [1, 3] -> [-1, 1]
#[test]
fn onnx_lower_extra_mean_variance_normalization_negative_axis() {
    let (actual, _) = single_input!(
        "MeanVarianceNormalization",
        vec![ints_attribute("axes", &[-2])],
        &[2, 2],
        &[1.0, 2.0, 3.0, 6.0]
    )
    .expect("lower MeanVarianceNormalization");

    assert_close!("MeanVarianceNormalization", actual, [-1.0, -1.0, 1.0, 1.0]);
}

#[test]
fn onnx_lower_extra_mean_variance_normalization_rejects_the_default_axes_on_rank_two() {
    let outcome = single_input!(
        "MeanVarianceNormalization",
        Vec::new(),
        &[2, 2],
        &[1.0, 2.0, 3.0, 6.0]
    );

    assert_rejected(
        &outcome,
        "MeanVarianceNormalization",
        "axis 2 is out of range for rank 2",
    );
}

macro_rules! lp_normalization_node_default_input {
    () => {
        [1.0, 2.0, 2.0, 3.0, 4.0, 0.0, 0.0, 5.0, 5.0, 6.0, 8.0, 0.0]
    };
}

macro_rules! lp_normalization_node_default_expected {
    ($unit:expr) => {
        [
            0.333_333_3,
            0.666_666_7,
            0.666_666_7,
            0.6,
            0.8,
            0.0,
            0.0,
            $unit,
            $unit,
            0.6,
            0.8,
            0.0,
        ]
    };
}

// node test test_lpnormalization_default: p = 2 along the last axis; the [3, 4, 0] rows keep their zero entries
#[test]
fn onnx_lower_extra_lp_normalization_node_default() {
    let input = lp_normalization_node_default_input!();
    let (actual, shape) = single_input!("LpNormalization", Vec::new(), &[2, 2, 3], &input)
        .expect("lower LpNormalization");

    let row_norm = (input[7] * input[7] + input[8] * input[8]).sqrt();
    let unit = input[7] / row_norm;
    assert_close!(
        "LpNormalization",
        actual,
        lp_normalization_node_default_expected!(unit)
    );
    assert_eq!(shape, vec![2, 2, 3]);
}

// p = 1 along axis 0 of [[1, -2, 0], [3, 2, 0]]: column norms 4, 4 and 0; the all-zero column stays zero
#[test]
fn onnx_lower_extra_lp_normalization_p_one_along_axis_zero() {
    let attribute = vec![int_attribute("axis", 0), int_attribute("p", 1)];
    let (actual, _) = single_input!(
        "LpNormalization",
        attribute,
        &[2, 3],
        &[1.0, -2.0, 0.0, 3.0, 2.0, 0.0]
    )
    .expect("lower LpNormalization");

    assert_close!("LpNormalization", actual, [0.25, -0.5, 0.0, 0.75, 0.5, 0.0]);
}

// a whole zero row has norm zero and normalizes to zeros, not NaN
#[test]
fn onnx_lower_extra_lp_normalization_zero_norm_gives_zero() {
    let (actual, _) = single_input!(
        "LpNormalization",
        Vec::new(),
        &[2, 2],
        &[0.0, 0.0, 3.0, 4.0]
    )
    .expect("lower LpNormalization");

    assert_close!("LpNormalization", actual, [0.0, 0.0, 0.6, 0.8]);
}

#[test]
fn onnx_lower_extra_lp_normalization_rejects_p_three() {
    let outcome = single_input!(
        "LpNormalization",
        vec![int_attribute("p", 3)],
        &[2, 2],
        &[1.0, 2.0, 3.0, 4.0]
    );

    assert_rejected(&outcome, "LpNormalization", "neither 1 nor 2");
}

macro_rules! group_norm_input {
    () => {
        [
            1.764052e0,
            4.001572e-1,
            9.787_38e-1,
            2.240893e0,
            1.867558e0,
            -9.772779e-1,
            9.500884e-1,
            -1.513572e-1,
            -1.032189e-1,
            4.105985e-1,
            1.440436e-1,
            1.454273e0,
            7.610377e-1,
            1.216_75e-1,
            4.438632e-1,
            3.336743e-1,
            1.494079e0,
            -2.051583e-1,
            3.130677e-1,
            -8.540958e-1,
            -2.552_99,
            6.536186e-1,
            8.644362e-1,
            -7.421_65e-1,
            2.269755e0,
            -1.454366e0,
            4.575852e-2,
            -1.871839e-1,
            1.532779e0,
            1.469359e0,
            1.549474e-1,
            3.781625e-1,
            -8.877857e-1,
            -1.980796e0,
            -3.479122e-1,
            1.563_49e-1,
            1.230291e0,
            1.202_38,
            -3.873268e-1,
            -3.023027e-1,
            -1.048553e0,
            -1.420018e0,
            -1.706_27,
            1.950775e0,
            -5.096522e-1,
            -4.380743e-1,
            -1.252795e0,
            7.774904e-1,
        ]
    };
}

macro_rules! group_norm {
    ($attribute:expr, $scale:expr, $bias:expr) => {
        run(
            vec![node(
                "GroupNormalization",
                &["x", "scale", "bias"],
                "y",
                $attribute,
            )],
            vec![
                float_tensor("x", &[3, 4, 2, 2], &group_norm_input!()),
                float_tensor("scale", &[($scale).len() as i64], $scale),
                float_tensor("bias", &[($bias).len() as i64], $bias),
            ],
        )
    };
}

macro_rules! group_norm_scale {
    () => {
        [-1.613898e0, -2.127403e-1, -8.954666e-1, 3.869025e-1]
    };
}

macro_rules! group_norm_bias {
    () => {
        [-5.108051e-1, -1.180632e0, -2.818223e-2, 4.283319e-1]
    };
}

macro_rules! group_normalization_node_example_expected {
    () => {
        [
            -1.899462e0,
            2.529234e-1,
            -6.601447e-1,
            -2.651973e0,
            -1.385213e0,
            -7.934201e-1,
            -1.194358e0,
            -9.652312e-1,
            1.061583e0,
            4.158516e-2,
            5.707334e-1,
            -2.030253e0,
            6.987644e-1,
            1.503737e-1,
            4.267192e-1,
            3.322086e-1,
            -2.722957e0,
            -4.065081e-1,
            -1.112968e0,
            4.781_42e-1,
            -7.449843e-1,
            -1.321204e0,
            -1.359088e0,
            -1.070385e0,
            -1.441394e0,
            1.577051e0,
            3.611821e-1,
            5.499848e-1,
            7.808494e-1,
            7.586398e-1,
            2.983375e-1,
            3.765067e-1,
            6.680413e-1,
            2.449824e0,
            -2.120_39e-1,
            -1.034065e0,
            -1.480_38,
            -1.474382e0,
            -1.132_78,
            -1.151_05,
            4.286_7e-1,
            7.150112e-1,
            9.356667e-1,
            -1.883341e0,
            4.104251e-1,
            4.342646e-1,
            1.629164e-1,
            8.391163e-1,
        ]
    };
}

// node test test_group_normalization_example: num_groups = 2 over 4 channels, scale and bias per channel
#[test]
fn onnx_lower_extra_group_normalization_node_example() {
    let attribute = vec![int_attribute("num_groups", 2)];
    let (actual, shape) = group_norm!(attribute, &group_norm_scale!(), &group_norm_bias!())
        .expect("lower GroupNormalization");

    assert_close!(
        "GroupNormalization",
        actual,
        group_normalization_node_example_expected!()
    );
    assert_eq!(shape, vec![3, 4, 2, 2]);
}

macro_rules! group_normalization_node_epsilon_expected {
    () => {
        [
            -1.892878e0,
            2.493019e-1,
            -6.594365e-1,
            -2.641819e0,
            -1.384243e0,
            -7.952563e-1,
            -1.194293e0,
            -9.662527e-1,
            1.035778e0,
            3.993_31e-2,
            5.565513e-1,
            -1.982845e0,
            6.923606e-1,
            1.569557e-1,
            4.267575e-1,
            3.344848e-1,
            -2.715115e0,
            -4.068778e-1,
            -1.110834e0,
            4.746363e-1,
            -7.465286e-1,
            -1.320706e0,
            -1.358455e0,
            -1.070776e0,
            -1.435646e0,
            1.570522e0,
            3.595985e-1,
            5.476333e-1,
            7.794156e-1,
            7.572963e-1,
            2.988663e-1,
            3.767175e-1,
            6.620793e-1,
            2.434_85,
            -2.135_5e-1,
            -1.031419e0,
            -1.478864e0,
            -1.472897e0,
            -1.133022e0,
            -1.151_2,
            4.269883e-1,
            7.122754e-1,
            9.321188e-1,
            -1.876512e0,
            4.104_91e-1,
            4.342427e-1,
            1.638933e-1,
            8.376043e-1,
        ]
    };
}

// node test test_group_normalization_epsilon: epsilon = 0.01
#[test]
fn onnx_lower_extra_group_normalization_node_epsilon() {
    let attribute = vec![
        float_attribute("epsilon", 0.01),
        int_attribute("num_groups", 2),
    ];
    let (actual, _) = group_norm!(attribute, &group_norm_scale!(), &group_norm_bias!())
        .expect("lower GroupNormalization");

    assert_close!(
        "GroupNormalization",
        actual,
        group_normalization_node_epsilon_expected!()
    );
}

// opset 18 per-group parameters [a, b] mean per-channel [a, a, b, b] with two channels per group
#[test]
fn onnx_lower_extra_group_normalization_per_group_parameters_expand_to_channels() {
    let attribute = || vec![int_attribute("num_groups", 2)];
    let (per_group, _) = group_norm!(attribute(), &[2.0, -1.5], &[0.5, 1.0])
        .expect("lower per-group GroupNormalization");
    let (per_channel, _) = group_norm!(attribute(), &[2.0, 2.0, -1.5, -1.5], &[0.5, 0.5, 1.0, 1.0])
        .expect("lower per-channel GroupNormalization");

    assert_close!("GroupNormalization", per_group, per_channel);
}

#[test]
fn onnx_lower_extra_group_normalization_rejects_a_group_count_that_does_not_divide_the_channels() {
    let outcome = group_norm!(
        vec![int_attribute("num_groups", 3)],
        &group_norm_scale!(),
        &group_norm_bias!()
    );

    assert_rejected(
        &outcome,
        "GroupNormalization",
        "does not divide the 4 channels",
    );
}

#[test]
fn onnx_lower_extra_group_normalization_rejects_a_parameter_that_is_neither_channels_nor_groups() {
    let outcome = group_norm!(
        vec![int_attribute("num_groups", 2)],
        &[1.0, 2.0, 3.0],
        &[0.0, 0.0, 0.0]
    );

    assert_rejected(
        &outcome,
        "GroupNormalization",
        "neither the channel count 4",
    );
}

#[test]
fn onnx_lower_extra_group_normalization_rejects_a_stash_type_other_than_float() {
    let attribute = vec![
        int_attribute("num_groups", 2),
        int_attribute("stash_type", 10),
    ];
    let outcome = group_norm!(attribute, &group_norm_scale!(), &group_norm_bias!());

    assert_rejected(&outcome, "GroupNormalization", "stash_type = 10");
}

macro_rules! rms_norm {
    ($attribute:expr, $shape:expr, $input:expr, $scale_shape:expr, $scale:expr) => {
        run(
            vec![node("RMSNormalization", &["x", "scale"], "y", $attribute)],
            vec![
                float_tensor("x", $shape, $input),
                float_tensor("scale", $scale_shape, $scale),
            ],
        )
    };
}

macro_rules! rms_norm_input {
    () => {
        [
            1.764052e0,
            4.001572e-1,
            9.787_38e-1,
            2.240893e0,
            1.867558e0,
            -9.772779e-1,
            9.500884e-1,
            -1.513572e-1,
            -1.032189e-1,
            4.105985e-1,
            1.440436e-1,
            1.454273e0,
        ]
    };
}

macro_rules! rms_normalization_node_axis_one_expected {
    () => {
        [
            1.427057e0,
            3.163694e-1,
            -2.492678e-1,
            -4.454_36e-1,
            1.983293e0,
            -1.014296e0,
            -3.176484e-1,
            3.949574e-2,
            -1.669269e-1,
            6.489611e-1,
            -7.333834e-2,
            -5.778935e-1,
        ]
    };
}

// node test test_rms_normalization_2d_axis1: the mean of squares runs over axis 1, scale of shape [4]
#[test]
fn onnx_lower_extra_rms_normalization_node_axis_one() {
    let scale = [1.230291e0, 1.202_38, -3.873268e-1, -3.023027e-1];
    let (actual, shape) = rms_norm!(
        vec![int_attribute("axis", 1)],
        &[3, 4],
        &rms_norm_input!(),
        &[4],
        &scale
    )
    .expect("lower RMSNormalization");

    assert_close!(
        "RMSNormalization",
        actual,
        rms_normalization_node_axis_one_expected!()
    );
    assert_eq!(shape, vec![3, 4]);
}

macro_rules! rms_normalization_node_three_dimensions_with_epsilon_input {
    () => {
        [
            1.764052e0,
            4.001572e-1,
            9.787_38e-1,
            2.240893e0,
            1.867558e0,
            -9.772779e-1,
            9.500884e-1,
            -1.513572e-1,
            -1.032189e-1,
            4.105985e-1,
            1.440436e-1,
            1.454273e0,
            7.610377e-1,
            1.216_75e-1,
            4.438632e-1,
            3.336743e-1,
            1.494079e0,
            -2.051583e-1,
            3.130677e-1,
            -8.540958e-1,
            -2.552_99,
            6.536186e-1,
            8.644362e-1,
            -7.421_65e-1,
            2.269755e0,
            -1.454366e0,
            4.575852e-2,
            -1.871839e-1,
            1.532779e0,
            1.469359e0,
        ]
    };
}

macro_rules! rms_normalization_node_three_dimensions_with_epsilon_expected {
    () => {
        [
            -6.282173e-1,
            4.320785e-1,
            1.800555e-1,
            1.933116e0,
            5.878596e-1,
            -6.099271e-1,
            8.811643e-3,
            -2.387568e-1,
            -1.157084e-2,
            1.457923e-1,
            2.395972e-1,
            -1.731255e0,
            -8.540404e-1,
            1.041851e-1,
            -4.599341e-1,
            -1.046917e-1,
            1.421335e0,
            -3.325215e-2,
            2.379391e-1,
            -2.368628e-1,
            -1.403782e0,
            5.340822e-3,
            1.201369e0,
            -7.329883e-2,
            7.100469e-1,
            -2.131338e0,
            -4.799298e-2,
            1.850681e-1,
            1.156311e0,
            -1.341421e0,
        ]
    };
}

macro_rules! rms_normalization_node_three_dimensions_with_epsilon_scale {
    () => {
        [
            -4.031769e-1,
            1.222445e0,
            2.082_75e-1,
            9.766_39e-1,
            3.563664e-1,
            7.065732e-1,
            1.050002e-2,
            1.785871e0,
            1.269121e-1,
            4.019894e-1,
            1.883151e0,
            -1.347759e0,
            -1.270485e0,
            9.693967e-1,
            -1.173123e0,
        ]
    };
}

// node test test_rms_normalization_3d_axis1_epsilon: axes 1 and 2 of [2, 3, 5] with epsilon = 0.1 and scale [3, 5]
#[test]
fn onnx_lower_extra_rms_normalization_node_three_dimensions_with_epsilon() {
    let input = rms_normalization_node_three_dimensions_with_epsilon_input!();
    let scale = rms_normalization_node_three_dimensions_with_epsilon_scale!();
    let attribute = vec![int_attribute("axis", 1), float_attribute("epsilon", 0.1)];
    let (actual, shape) =
        rms_norm!(attribute, &[2, 3, 5], &input, &[3, 5], &scale).expect("lower RMSNormalization");

    assert_close!(
        "RMSNormalization",
        actual,
        rms_normalization_node_three_dimensions_with_epsilon_expected!()
    );
    assert_eq!(shape, vec![2, 3, 5]);
}

macro_rules! rms_normalization_node_negative_axis_input {
    () => {
        [
            1.764052e0,
            4.001572e-1,
            9.787_38e-1,
            2.240893e0,
            1.867558e0,
            -9.772779e-1,
            9.500884e-1,
            -1.513572e-1,
            -1.032189e-1,
            4.105985e-1,
            1.440436e-1,
            1.454273e0,
        ]
    };
}

macro_rules! rms_normalization_node_negative_axis_expected {
    () => {
        [
            3.370456e0,
            -4.898944e-1,
            3.769959e-2,
            -3.530919e-1,
            2.409639e0,
            -1.208771e0,
            1.239215e-1,
            -4.818144e-2,
            7.713747e-2,
            -6.846292e-1,
            -4.218535e-2,
            1.913989e-1,
        ]
    };
}

macro_rules! rms_normalization_node_negative_axis_scale {
    () => {
        [
            2.269755e0,
            -1.454366e0,
            4.575852e-2,
            -1.871839e-1,
            1.532779e0,
            1.469359e0,
            1.549474e-1,
            3.781625e-1,
            -8.877857e-1,
            -1.980796e0,
            -3.479122e-1,
            1.563_49e-1,
        ]
    };
}

// node test test_rms_normalization_2d_axis_negative_2: axis = -2 normalizes over every element of [3, 4]
#[test]
fn onnx_lower_extra_rms_normalization_node_negative_axis() {
    let input = rms_normalization_node_negative_axis_input!();
    let scale = rms_normalization_node_negative_axis_scale!();
    let (actual, _) = rms_norm!(
        vec![int_attribute("axis", -2)],
        &[3, 4],
        &input,
        &[3, 4],
        &scale
    )
    .expect("lower RMSNormalization");

    assert_close!(
        "RMSNormalization",
        actual,
        rms_normalization_node_negative_axis_expected!()
    );
}

// default axis -1 and epsilon 1e-5 on the row [3, 4]: mean of squares 12.50001, so 3 / 3.5355353 and 4 / 3.5355353 * 2
#[test]
fn onnx_lower_extra_rms_normalization_defaults_to_the_last_axis() {
    let (actual, _) = rms_norm!(Vec::new(), &[1, 2], &[3.0, 4.0], &[2], &[1.0, 2.0])
        .expect("lower RMSNormalization");

    assert_close!("RMSNormalization", actual, [0.848_527_8, 2.262_740_8]);
}

#[test]
fn onnx_lower_extra_rms_normalization_rejects_a_stash_type_other_than_float() {
    let outcome = rms_norm!(
        vec![int_attribute("stash_type", 10)],
        &[1, 2],
        &[3.0, 4.0],
        &[2],
        &[1.0, 2.0]
    );

    assert_rejected(&outcome, "RMSNormalization", "stash_type = 10");
}

#[test]
fn onnx_lower_extra_rms_normalization_rejects_a_scale_that_does_not_broadcast() {
    let outcome = rms_norm!(Vec::new(), &[1, 2], &[3.0, 4.0], &[3], &[1.0, 2.0, 3.0]);

    assert_rejected(
        &outcome,
        "RMSNormalization",
        "incompatible broadcast extents 2 and 3",
    );
}

const REDUCE_SHAPE: [i64; 3] = [3, 2, 2];
const REDUCE_DATA: [ConstantLiteral; 12] = [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
];

// a whole-tensor reduction (Prod is 12!) sits far above the absolute tolerance's resolution, so the result is compared as a ratio to `whole`, through assert_close!
fn ratio_to(actual: &[ConstantLiteral], whole: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
    actual.iter().map(|value| value / whole[0]).collect()
}

// the logical shape (`Lowered::graph_output_shapes`, virtual keepdims axes included); the control is off by one rank
macro_rules! assert_shape {
    ($shape:expr, $expected:expr) => {{
        let shape = $shape;
        let expected = $expected;
        let mut longer = expected.clone();
        longer.push(1);

        assert_eq!(shape, expected);
        assert_ne!(shape, longer);
    }};
}

// the node tests' input is [3, 2, 2]; `per_axis` is the reduction over axis 1 and `whole` over every axis
macro_rules! reduce_spec {
    ($module:ident, $op_type:literal, $data:expr, $per_axis:expr, $whole:expr) => {
        mod $module {
            use super::*;

            #[test]
            fn keepdims_defaults_to_one_with_axes_as_input() {
                let (actual, shape) =
                    reduce!($op_type, Vec::new(), Some(&[1]), &REDUCE_SHAPE, $data).expect("lower");

                assert_close!($op_type, actual, $per_axis);
                assert_shape!(shape, vec![3, 1, 2]);
            }

            #[test]
            fn keepdims_zero_drops_the_reduced_axis() {
                let attribute = vec![int_attribute("keepdims", 0)];
                let (actual, shape) =
                    reduce!($op_type, attribute, Some(&[1]), &REDUCE_SHAPE, $data).expect("lower");

                assert_close!($op_type, actual, $per_axis);
                assert_shape!(shape, vec![3, 2]);
            }

            #[test]
            fn negative_axes_wrap() {
                let (actual, shape) =
                    reduce!($op_type, Vec::new(), Some(&[-2]), &REDUCE_SHAPE, $data)
                        .expect("lower");

                assert_close!($op_type, actual, $per_axis);
                assert_shape!(shape, vec![3, 1, 2]);
            }

            #[test]
            fn axes_attribute_is_the_pre_opset_18_form() {
                let attribute = vec![ints_attribute("axes", &[1]), int_attribute("keepdims", 0)];
                let (actual, shape) =
                    reduce!($op_type, attribute, None, &REDUCE_SHAPE, $data).expect("lower");

                assert_close!($op_type, actual, $per_axis);
                assert_shape!(shape, vec![3, 2]);
            }

            #[test]
            fn empty_axes_input_reduces_every_axis() {
                let (actual, shape) =
                    reduce!($op_type, Vec::new(), Some(&[]), &REDUCE_SHAPE, $data).expect("lower");

                assert_close!($op_type, ratio_to(&actual, &$whole), [1.0]);
                assert_shape!(shape, vec![1, 1, 1]);
            }

            #[test]
            fn absent_axes_reduce_every_axis() {
                let (actual, shape) =
                    reduce!($op_type, Vec::new(), None, &REDUCE_SHAPE, $data).expect("lower");

                assert_close!($op_type, ratio_to(&actual, &$whole), [1.0]);
                assert_shape!(shape, vec![1, 1, 1]);
            }

            #[test]
            fn noop_with_empty_axes_is_the_identity() {
                let attribute = vec![int_attribute("noop_with_empty_axes", 1)];
                let (actual, shape) =
                    reduce!($op_type, attribute, Some(&[]), &REDUCE_SHAPE, $data).expect("lower");

                assert_close!($op_type, actual, $data.to_vec());
                assert_shape!(shape, vec![3, 2, 2]);
            }
        }
    };
}

// node tests test_reduce_sum_*: data 1..=12, axes = [1] gives [4, 6, 12, 14, 20, 22], every axis 78
reduce_spec!(
    reduce_sum,
    "ReduceSum",
    &REDUCE_DATA,
    [4.0, 6.0, 12.0, 14.0, 20.0, 22.0],
    [78.0]
);

// node tests test_reduce_max_*: axes = [1] gives the per-slice maxima, every axis 60
reduce_spec!(
    reduce_max,
    "ReduceMax",
    &[
        5.0, 1.0, 20.0, 2.0, 30.0, 1.0, 40.0, 2.0, 55.0, 1.0, 60.0, 2.0
    ],
    [20.0, 2.0, 40.0, 2.0, 60.0, 2.0],
    [60.0]
);

// node tests test_reduce_min_*: same data as the max node tests, axes = [1] gives the per-slice minima, every axis 1
reduce_spec!(
    reduce_min,
    "ReduceMin",
    &[
        5.0, 1.0, 20.0, 2.0, 30.0, 1.0, 40.0, 2.0, 55.0, 1.0, 60.0, 2.0
    ],
    [5.0, 1.0, 30.0, 1.0, 55.0, 1.0],
    [1.0]
);

// node tests test_reduce_prod_*: data 1..=12, axes = [1] gives [3, 8, 35, 48, 99, 120], every axis 12!
reduce_spec!(
    reduce_prod,
    "ReduceProd",
    &REDUCE_DATA,
    [3.0, 8.0, 35.0, 48.0, 99.0, 120.0],
    [479_001_600.0]
);

// node tests test_reduce_mean_*: same data as the max node tests, axes = [1] gives the per-slice means, every axis 18.25
reduce_spec!(
    reduce_mean,
    "ReduceMean",
    &[
        5.0, 1.0, 20.0, 2.0, 30.0, 1.0, 40.0, 2.0, 55.0, 1.0, 60.0, 2.0
    ],
    [12.5, 1.5, 35.0, 1.5, 57.5, 1.5],
    [18.25]
);

// node test test_floor_example: x = [-1.5, 1.2, 2] -> [-2, 1, 2]
#[test]
fn onnx_lower_extra_floor_node_example() {
    assert_activation_on!("Floor", Vec::new(), [-1.5, 1.2, 2.0], [-2.0, 1.0, 2.0]);
}

// node test test_ceil_example: x = [-1.5, 1.2] -> [-1, 2]
#[test]
fn onnx_lower_extra_ceil_node_example() {
    assert_activation_on!("Ceil", Vec::new(), [-1.5, 1.2], [-1.0, 2.0]);
}

// node test test_round: halves go to the even neighbour, both signs
#[test]
fn onnx_lower_extra_round_node_ties_to_even() {
    assert_activation_on!(
        "Round",
        Vec::new(),
        [
            0.1, 0.5, 0.9, 1.2, 1.5, 1.8, 2.3, 2.5, 2.7, -1.1, -1.5, -1.9, -2.2, -2.5, -2.8
        ],
        [
            0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, -1.0, -2.0, -2.0, -2.0, -2.0, -3.0
        ]
    );
}

macro_rules! mod_outcome {
    ($attribute:expr, $dividend:expr, $divisor:expr $(,)?) => {
        run(
            vec![node("Mod", &["x", "z"], "y", $attribute)],
            vec![$dividend, $divisor],
        )
    };
}

fn live_input(name: &'static str, element_type: i32, length: i64) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: element_type,
                shape: Some(TensorShapeProto {
                    dim: vec![Dimension {
                        value: Some(DimensionValue::Value(length)),
                        denotation: "",
                    }],
                }),
            })),
            denotation: "",
        }),
        doc_string: "",
    }
}

fn live_mod(
    element_type: i32,
    attribute: Vec<AttributeProto<'static>>,
    operands: (&[ConstantLiteral], &[ConstantLiteral]),
) -> Result<Vec<ConstantLiteral>, LowerError> {
    live_binary("Mod", element_type, attribute, operands)
}

fn live_binary(
    op_type: &'static str,
    element_type: i32,
    attribute: Vec<AttributeProto<'static>>,
    operands: (&[ConstantLiteral], &[ConstantLiteral]),
) -> Result<Vec<ConstantLiteral>, LowerError> {
    live_binary_typed(op_type, (element_type, element_type), attribute, operands)
}

fn live_binary_typed(
    op_type: &'static str,
    (lhs_type, rhs_type): (i32, i32),
    attribute: Vec<AttributeProto<'static>>,
    (dividend, divisor): (&[ConstantLiteral], &[ConstantLiteral]),
) -> Result<Vec<ConstantLiteral>, LowerError> {
    let graph = GraphProto {
        node: vec![node(op_type, &["x", "z"], "y", attribute)],
        name: "live_binary",
        input: vec![
            live_input("x", lhs_type, dividend.len() as i64),
            live_input("z", rhs_type, divisor.len() as i64),
        ],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let named = [("x", dividend), ("z", divisor)];
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
        .expect("the lowered program evaluates on the cpu backend");
    let (data, _) = evaluated.get(output).expect("the graph output is present");
    Ok(data.to_vec())
}

const MIXED_SIGN_DIVIDEND: [ConstantLiteral; 6] = [-4.0, 7.0, 5.0, 4.0, -7.0, 8.0];
const MIXED_SIGN_DIVISOR: [ConstantLiteral; 6] = [2.0, -3.0, 8.0, -2.0, 3.0, 5.0];

// node test test_mod_int64_fmod: an integer input with fmod = 1 keeps the dividend's sign
#[test]
fn onnx_lower_extra_mod_live_integer_fmod_one_takes_the_dividend_sign() {
    let actual = live_mod(
        6,
        vec![int_attribute("fmod", 1)],
        (&MIXED_SIGN_DIVIDEND, &MIXED_SIGN_DIVISOR),
    )
    .expect("integer Mod with fmod 1 lowers");

    assert_eq!(actual, [0.0, 1.0, 5.0, 0.0, -1.0, 3.0]);
    assert_ne!(
        actual,
        [0.0, -2.0, 5.0, 0.0, 2.0, 3.0],
        "control: the divisor's sign would differ"
    );
}

// node test test_mod_mixed_sign_int8: fmod = 0 takes the divisor's sign
#[test]
fn onnx_lower_extra_mod_live_signed_integer_takes_the_divisor_sign() {
    let actual = live_mod(3, Vec::new(), (&MIXED_SIGN_DIVIDEND, &MIXED_SIGN_DIVISOR))
        .expect("integer Mod with fmod 0 lowers");

    assert_eq!(actual, [0.0, -2.0, 5.0, 0.0, 2.0, 3.0]);
    assert_ne!(
        actual,
        [0.0, 1.0, 5.0, 0.0, -1.0, 3.0],
        "control: the dividend's sign would differ"
    );
}

// node test test_mod_uint8: x = [4, 7, 5], y = [2, 3, 8] -> [0, 1, 5]
#[test]
fn onnx_lower_extra_mod_live_unsigned_integer_matches_the_node_test() {
    let actual =
        live_mod(2, Vec::new(), (&[4.0, 7.0, 5.0], &[2.0, 3.0, 8.0])).expect("unsigned Mod lowers");

    assert_eq!(actual, [0.0, 1.0, 5.0]);
    assert_ne!(
        actual,
        [0.0, 1.0, 4.0],
        "control: an altered remainder differs"
    );
}

#[test]
fn onnx_lower_extra_mod_integer_constant_past_the_exact_range_is_refused_by_limit() {
    let graph = GraphProto {
        node: vec![node("Mod", &["x", "z"], "y", Vec::new())],
        name: "past_exact",
        input: vec![live_input("x", 6, 1)],
        initializer: vec![TensorProto {
            dims: vec![1],
            data_type: 6,
            int32_data: vec![20_000_001],
            name: "z",
            ..TensorProto::default()
        }],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };

    let outcome = lower_graph(&graph);

    assert!(
        matches!(&outcome, Err(LowerError::UnsupportedShape { reason, .. }) if reason.contains("16777216")),
        "{outcome:?}"
    );
}

// node test test_div_int32_trunc: x = [-3, 3, -3, 3], y = [2, 2, -2, -2] -> [-1, 1, 1, -1]
#[test]
fn onnx_lower_extra_div_signed_integer_truncates_toward_zero() {
    let actual = live_binary(
        "Div",
        6,
        Vec::new(),
        (&[-3.0, 3.0, -3.0, 3.0], &[2.0, 2.0, -2.0, -2.0]),
    )
    .expect("signed integer Div lowers");

    assert_eq!(actual, [-1.0, 1.0, 1.0, -1.0]);
    assert_ne!(
        actual,
        [-2.0, 1.0, 1.0, -2.0],
        "control: a floor would differ"
    );
}

// node tests test_pow_types_int32_int32 and test_pow_types_int32_float32: [1, 2, 3] ^ [4, 5, 6]
#[test]
fn onnx_lower_extra_pow_integer_base_is_exact() {
    let base = [1.0, 2.0, 3.0];
    let exponent = [4.0, 5.0, 6.0];
    let same = live_binary("Pow", 6, Vec::new(), (&base, &exponent)).expect("int32 Pow lowers");
    let mixed = live_binary_typed("Pow", (6, 1), Vec::new(), (&base, &exponent))
        .expect("mixed-type Pow lowers");

    assert_eq!(same, [1.0, 32.0, 729.0]);
    assert_eq!(mixed, [1.0, 32.0, 729.0]);
    assert_ne!(same, [1.0, 31.0, 729.0], "control: an inexact 31 differs");
}

#[test]
fn onnx_lower_extra_pow_integer_base_refuses_a_non_integral_exponent() {
    let outcome = live_binary_typed("Pow", (6, 1), Vec::new(), (&[4.0], &[0.5]));

    assert!(outcome.is_err() || outcome.as_ref().is_ok_and(|data| data[0].is_nan()));
    assert_ne!(outcome.ok(), Some(vec![2.0]), "control: 2 is not produced");
}

#[test]
fn onnx_lower_extra_pow_integer_base_refuses_a_result_past_the_limit() {
    let outcome = live_binary("Pow", 6, Vec::new(), (&[3.0], &[16.0]));

    assert!(outcome.is_err() || outcome.as_ref().is_ok_and(|data| data[0].is_nan()));
    assert_ne!(outcome.ok(), Some(vec![43_046_721.0]), "control: no value");
}

// node test test_div_uint8 shape: an unsigned quotient with a fraction drops it
#[test]
fn onnx_lower_extra_div_unsigned_integer_drops_the_fraction() {
    let actual = live_binary("Div", 2, Vec::new(), (&[23.0, 7.0, 5.0], &[5.0, 2.0, 8.0]))
        .expect("unsigned integer Div lowers");

    assert_eq!(actual, [4.0, 3.0, 0.0]);
    assert_ne!(actual, [5.0, 4.0, 1.0], "control: a ceiling would differ");
}

#[test]
fn onnx_lower_extra_mod_fmod_one_integer_constant_past_the_exact_range_is_refused_by_limit() {
    let graph = GraphProto {
        node: vec![node(
            "Mod",
            &["x", "z"],
            "y",
            vec![int_attribute("fmod", 1)],
        )],
        name: "past_exact_fmod",
        input: vec![live_input("x", 6, 1)],
        initializer: vec![TensorProto {
            dims: vec![1],
            data_type: 6,
            int32_data: vec![20_000_001],
            name: "z",
            ..TensorProto::default()
        }],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };

    let outcome = lower_graph(&graph);

    assert!(
        matches!(&outcome, Err(LowerError::UnsupportedShape { reason, .. }) if reason.contains("integer Mod operand") && reason.contains("16777216")),
        "{outcome:?}"
    );
    assert!(
        !matches!(&outcome, Err(LowerError::UnsupportedShape { reason, .. }) if reason.contains("33554432")),
        "control: a wrong limit is not named"
    );
}

#[test]
fn onnx_lower_extra_mod_live_float_without_fmod_still_names_the_attribute() {
    let outcome = live_mod(1, Vec::new(), (&[5.0], &[3.0]));

    assert!(
        matches!(&outcome, Err(LowerError::UnsupportedShape { reason, .. }) if reason.contains("floating")),
        "{outcome:?}"
    );
}

// node test test_mod_mixed_sign_float32: fmod = 1 keeps the dividend's sign
#[test]
fn onnx_lower_extra_mod_float_fmod_takes_the_dividend_sign() {
    let (actual, _) = mod_outcome!(
        vec![int_attribute("fmod", 1)],
        float_tensor("x", &[6], &[-4.3, 7.2, 5.0, 4.3, -7.2, 8.0]),
        float_tensor("z", &[6], &[2.1, -1.4, 3.5, -2.1, 5.5, 1.0]),
    )
    .expect("lower Mod");

    assert_close!("Mod", actual, [-0.1, 0.2, 1.5, 0.1, -1.7, 0.0]);
}

// Operators.md Mod: a floating input with fmod = 0 is an error; the message names the attribute
#[test]
fn onnx_lower_extra_mod_float_without_fmod_names_the_attribute() {
    let outcome = mod_outcome!(
        Vec::new(),
        float_tensor("x", &[1], &[5.0]),
        float_tensor("z", &[1], &[3.0]),
    );

    assert!(
        matches!(&outcome, Err(LowerError::UnsupportedShape { reason, .. }) if reason.contains("fmod")),
        "{outcome:?}"
    );
}

// the control: the same pair with fmod = 1 lowers, so the error above comes from the attribute
#[test]
fn onnx_lower_extra_mod_float_with_fmod_one_does_not_name_the_attribute() {
    let outcome = mod_outcome!(
        vec![int_attribute("fmod", 1)],
        float_tensor("x", &[1], &[5.0]),
        float_tensor("z", &[1], &[3.0]),
    );

    assert!(outcome.is_ok(), "{outcome:?}");
}

// node tests test_mod_int64_fmod, test_mod_mixed_sign_int*: integer Mod over
// lower-time constants folds at lower time (PROXIMAONNX-141); live integer Mod
// lowers to the floor form (the tests above)
#[test]
fn onnx_lower_extra_mod_integer_constants_fold_at_lower_time() {
    let (actual, _) = mod_outcome!(
        Vec::new(),
        int64_tensor("x", &[5, -5]),
        int64_tensor("z", &[3, 3]),
    )
    .expect("integer Mod over constants folds at lower time");

    assert_close!("Mod", actual, [2.0, 1.0]);
}

// node test test_sin_example: x = [-1, 0, 1] -> [-0.84147096, 0, 0.84147096]
#[test]
fn onnx_lower_extra_sin_node_example() {
    assert_activation_on!(
        "Sin",
        Vec::new(),
        [-1.0, 0.0, 1.0],
        [-0.841_470_96, 0.0, 0.841_470_96]
    );
}

// node test test_cos_example: x = [-1, 0, 1] -> [0.5403023, 1, 0.5403023]
#[test]
fn onnx_lower_extra_cos_node_example() {
    assert_activation_on!(
        "Cos",
        Vec::new(),
        [-1.0, 0.0, 1.0],
        [0.540_302_3, 1.0, 0.540_302_3]
    );
}

// node test test_tan_example: x = [-1, 0, 1] -> [-1.5574077, 0, 1.5574077]
#[test]
fn onnx_lower_extra_tan_node_example() {
    assert_activation_on!(
        "Tan",
        Vec::new(),
        [-1.0, 0.0, 1.0],
        [-1.557_407_7, 0.0, 1.557_407_7]
    );
}

// node test test_asin_example: x = [-0.5, 0, 0.5]; checked through sin(asin(x)) = x and the principal range
#[test]
fn onnx_lower_extra_asin_node_example_inverts_sin() {
    let input = [-0.5, 0.0, 0.5];
    let (actual, _) = run(
        vec![node("Asin", &["x"], "y", Vec::new())],
        vec![float_tensor("x", &[input.len() as i64], &input)],
    )
    .expect("lower Asin");

    assert_eq!(actual.len(), input.len(), "one result per input");
    for (found, wanted) in actual.iter().zip(input) {
        assert!((found.sin() - wanted).abs() < 1e-6, "sin(asin({wanted}))");
        assert!(
            found.cos() >= 0.0,
            "asin({wanted}) is in the principal range"
        );
        assert!(
            (found.sin() - (wanted + 0.1)).abs() > 1e-3,
            "altered control"
        );
    }
}

// node test test_acos_example: x = [-0.5, 0, 0.5]; checked through cos(acos(x)) = x and the principal range
#[test]
fn onnx_lower_extra_acos_node_example_inverts_cos() {
    let input = [-0.5, 0.0, 0.5];
    let (actual, _) = run(
        vec![node("Acos", &["x"], "y", Vec::new())],
        vec![float_tensor("x", &[input.len() as i64], &input)],
    )
    .expect("lower Acos");

    assert_eq!(actual.len(), input.len(), "one result per input");
    for (found, wanted) in actual.iter().zip(input) {
        assert!((found.cos() - wanted).abs() < 1e-6, "cos(acos({wanted}))");
        assert!(
            found.sin() >= 0.0,
            "acos({wanted}) is in the principal range"
        );
        assert!(
            (found.cos() - (wanted + 0.1)).abs() > 1e-3,
            "altered control"
        );
    }
}

// node test test_atan_example: x = [-1, 0, 1]; checked through tan(atan(x)) = x and oddness
#[test]
fn onnx_lower_extra_atan_node_example_inverts_tan() {
    let input = [-1.0, 0.0, 1.0];
    let (actual, _) = run(
        vec![node("Atan", &["x"], "y", Vec::new())],
        vec![float_tensor("x", &[input.len() as i64], &input)],
    )
    .expect("lower Atan");

    assert_eq!(actual.len(), input.len(), "one result per input");
    for (found, wanted) in actual.iter().zip(input) {
        assert!((found.tan() - wanted).abs() < 1e-6, "tan(atan({wanted}))");
        assert!(
            (found.tan() - (wanted + 0.1)).abs() > 1e-3,
            "altered control"
        );
    }
    assert!((actual[0] + actual[2]).abs() < 1e-7, "atan is odd");
}

// node test test_sinh_example: x = [-1, 0, 1] -> [-1.1752012, 0, 1.1752012]
#[test]
fn onnx_lower_extra_sinh_node_example() {
    assert_activation_on!(
        "Sinh",
        Vec::new(),
        [-1.0, 0.0, 1.0],
        [-1.175_201_2, 0.0, 1.175_201_2]
    );
}

// node test test_cosh_example: x = [-1, 0, 1] -> [1.5430807, 1, 1.5430807]
#[test]
fn onnx_lower_extra_cosh_node_example() {
    assert_activation_on!(
        "Cosh",
        Vec::new(),
        [-1.0, 0.0, 1.0],
        [1.543_080_6, 1.0, 1.543_080_6]
    );
}

// node test test_asinh_example: x = [-1, 0, 1] -> [-0.8813736, 0, 0.8813736]
#[test]
fn onnx_lower_extra_asinh_node_example() {
    assert_activation_on!(
        "Asinh",
        Vec::new(),
        [-1.0, 0.0, 1.0],
        [-0.881_373_6, 0.0, 0.881_373_6]
    );
}

// node test test_acosh_example: x = [10, e, 1] -> [2.993223, 1.657454, 0]; 2.5 stands in for e
#[test]
fn onnx_lower_extra_acosh_node_example() {
    assert_activation_on!(
        "Acosh",
        Vec::new(),
        [10.0, 2.5, 1.0],
        [2.993_223, 1.566_799, 0.0]
    );
}

// node test test_atanh_example: x = [-0.5, 0, 0.5] -> [-0.5493061, 0, 0.5493061]
#[test]
fn onnx_lower_extra_atanh_node_example() {
    assert_activation_on!(
        "Atanh",
        Vec::new(),
        [-0.5, 0.0, 0.5],
        [-0.549_306_1, 0.0, 0.549_306_1]
    );
}
