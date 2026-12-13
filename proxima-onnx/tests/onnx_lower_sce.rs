//! `SoftmaxCrossEntropyLoss` lowered through [`proxima_onnx::lower::lower_graph`]
//! and evaluated on the CPU backend, on the ONNX node tests' own values:
//! `test_sce_none`/`test_sce_sum`/`test_sce_mean` (the `[3, 5]` scores and
//! `[1, 4, 3]` targets), `test_sce_none_weights`/`test_sce_mean_weight` (the
//! `[0.9, 0.7, 0.8, 0.9, 0.9]` weight), `test_sce_mean_no_weight_ii`
//! (`ignore_index = 2`), `test_sce_mean_3d`, `test_sce_mean_no_weight_ii_4d`
//! and `test_sce_mean_log_prob` (the optional second output). Each case
//! compares through the shared `assert_close!`, whose control alters the
//! expectation and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

fn float_tensor<'a>(name: &'a str, dims: &[i64], data: &[ConstantLiteral]) -> TensorProto<'a> {
    TensorProto {
        dims: dims.to_vec(),
        data_type: 1,
        float_data: data.to_vec(),
        name,
        ..TensorProto::default()
    }
}

fn int_tensor<'a>(name: &'a str, dims: &[i64], data: &[i64]) -> TensorProto<'a> {
    TensorProto {
        dims: dims.to_vec(),
        data_type: 7,
        int64_data: data.to_vec(),
        name,
        ..TensorProto::default()
    }
}

fn int_attribute(name: &str, value: i64) -> AttributeProto<'_> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn str_attribute<'a>(name: &'a str, value: &'a [u8]) -> AttributeProto<'a> {
    AttributeProto {
        name,
        s: value,
        ..AttributeProto::default()
    }
}

// every graph output as (name, data, shape), in graph-output order
fn run(
    inputs: &[&str],
    outputs: &[&str],
    attribute: Vec<AttributeProto<'_>>,
    initializer: Vec<TensorProto<'_>>,
) -> Vec<(String, Vec<ConstantLiteral>, Vec<u64>)> {
    let node = NodeProto {
        input: inputs.to_vec(),
        output: outputs.to_vec(),
        op_type: "SoftmaxCrossEntropyLoss",
        name: "sce",
        attribute,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "sce_graph",
        initializer,
        output: outputs
            .iter()
            .map(|name| ValueInfoProto {
                name,
                ..ValueInfoProto::default()
            })
            .collect(),
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let ids: Vec<_> = lowered
        .graph_outputs
        .iter()
        .map(|(_, output_id)| *output_id)
        .collect();
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &ids).expect("the lowered program evaluates");
    lowered
        .graph_outputs
        .iter()
        .enumerate()
        .map(|(index, (name, id))| {
            let data = evaluated
                .get(*id)
                .expect("the output is present")
                .0
                .to_vec();
            let shape = lowered.graph_output_shapes[index].1.clone();
            (name.clone(), data, shape)
        })
        .collect()
}

// the single loss output as (data, shape)
fn loss(
    inputs: &[&str],
    attribute: Vec<AttributeProto<'_>>,
    initializer: Vec<TensorProto<'_>>,
) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let mut outputs = run(inputs, &["loss"], attribute, initializer);
    assert_eq!(outputs.len(), 1, "one declared output");
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "loss", "the loss output name");
    (data, shape)
}

// test_sce_none / test_sce_sum / test_sce_mean scores: shape [3, 5]
const SCORES: [ConstantLiteral; 15] = [
    0.548_813_5,
    0.715_189_3,
    0.602_763_4,
    0.544_883_2,
    0.423_654_8,
    0.645_894_1,
    0.437_587_2,
    0.891_773,
    0.963_662_7,
    0.383_441_5,
    0.791_725,
    0.528_894_9,
    0.568_044_5,
    0.925_596_7,
    0.071_036_06,
];

// test_sce_none / test_sce_sum / test_sce_mean targets: shape [3]
const TARGETS: [i64; 3] = [1, 4, 3];

// test_sce_none_weights / test_sce_mean_weight weight: shape [5]
const WEIGHTS: [ConstantLiteral; 5] = [0.9, 0.7, 0.8, 0.9, 0.9];

fn reduction(mode: &'static [u8]) -> Vec<AttributeProto<'static>> {
    vec![str_attribute("reduction", mode)]
}

fn base(weight: bool) -> (Vec<&'static str>, Vec<TensorProto<'static>>) {
    let mut initializer = vec![
        float_tensor("x", &[3, 5], &SCORES),
        int_tensor("t", &[3], &TARGETS),
    ];
    let mut inputs = vec!["x", "t"];
    if weight {
        initializer.push(float_tensor("w", &[5], &WEIGHTS));
        inputs.push("w");
    }
    (inputs, initializer)
}

#[test]
fn reduction_none_gives_the_negated_log_probability_per_row() {
    let (inputs, initializer) = base(false);
    let out = loss(&inputs, reduction(b"none"), initializer);
    assert_close!("sce none", out, [1.465_779, 1.917_614, 1.300_762], vec![3]);
}

#[test]
fn reduction_sum_adds_the_row_losses_into_a_scalar() {
    let (inputs, initializer) = base(false);
    let out = loss(&inputs, reduction(b"sum"), initializer);
    assert_close!("sce sum", out, [4.684_155], Vec::<u64>::new());
}

#[test]
fn reduction_mean_is_the_default_and_divides_by_the_row_count() {
    let (inputs, initializer) = base(false);
    let out = loss(&inputs, Vec::new(), initializer);
    assert_close!("sce mean", out, [1.561_385], Vec::<u64>::new());
}

#[test]
fn class_weight_scales_each_row_and_mean_divides_by_the_applied_weights() {
    let (inputs, initializer) = base(true);
    let none = loss(&inputs, reduction(b"none"), initializer);
    assert_close!(
        "sce weight none",
        none,
        [1.026_045, 1.725_852, 1.170_686],
        vec![3]
    );
    let (inputs, initializer) = base(true);
    let mean = loss(&inputs, Vec::new(), initializer);
    assert_close!("sce weight mean", mean, [1.569_033], Vec::<u64>::new());
}

#[test]
fn ignore_index_zeroes_its_rows_and_drops_them_from_the_mean_denominator() {
    // test_sce_mean_no_weight_ii: targets [2, 4, 3] with ignore_index 2
    let initializer = vec![
        float_tensor("x", &[3, 5], &SCORES),
        int_tensor("t", &[3], &[2, 4, 3]),
    ];
    let attribute = vec![
        int_attribute("ignore_index", 2),
        str_attribute("reduction", b"mean"),
    ];
    let out = loss(&["x", "t"], attribute, initializer);
    assert_close!("sce ii mean", out, [1.609_188], Vec::<u64>::new());
}

#[test]
fn three_dimensional_input_picks_the_class_per_trailing_position() {
    // test_sce_mean_3d: scores [3, 5, 2], targets [3, 2]
    let scores = [
        0.548_813_5,
        0.715_189_3,
        0.602_763_4,
        0.544_883_2,
        0.423_654_8,
        0.645_894_1,
        0.437_587_2,
        0.891_773,
        0.963_662_7,
        0.383_441_5,
        0.791_725,
        0.528_894_9,
        0.568_044_5,
        0.925_596_7,
        0.071_036_06,
        0.087_129_3,
        0.020_218_4,
        0.832_619_8,
        0.778_156_8,
        0.870_012_2,
        0.978_618_3,
        0.799_158_6,
        0.461_479_4,
        0.780_529_2,
        0.118_274_4,
        0.639_921,
        0.143_353_3,
        0.944_668_9,
        0.521_848_3,
        0.414_661_9,
    ];
    let initializer = vec![
        float_tensor("x", &[3, 5, 2], &scores),
        int_tensor("t", &[3, 2], &[3, 3, 2, 4, 2, 0]),
    ];
    let out = loss(&["x", "t"], reduction(b"mean"), initializer);
    assert_close!("sce 3d mean", out, [1.692_594], Vec::<u64>::new());
}

#[test]
fn four_dimensional_input_with_ignore_index_and_mean_reduction() {
    // test_sce_mean_no_weight_ii_4d: scores [3, 5, 2, 7], targets [3, 2, 7], ignore_index 2
    let scores = [
        0.548_813_5,
        0.715_189_3,
        0.602_763_4,
        0.544_883_2,
        0.423_654_8,
        0.645_894_1,
        0.437_587_2,
        0.891_773,
        0.963_662_7,
        0.383_441_5,
        0.791_725,
        0.528_894_9,
        0.568_044_5,
        0.925_596_7,
        0.071_036_06,
        0.087_129_3,
        0.020_218_4,
        0.832_619_8,
        0.778_156_8,
        0.870_012_2,
        0.978_618_3,
        0.799_158_6,
        0.461_479_4,
        0.780_529_2,
        0.118_274_4,
        0.639_921,
        0.143_353_3,
        0.944_668_9,
        0.521_848_3,
        0.414_661_9,
        0.264_555_6,
        0.774_233_7,
        0.456_150_3,
        0.568_433_9,
        0.018_789_8,
        0.617_635_5,
        0.612_095_7,
        0.616_934,
        0.943_748_1,
        0.681_820_3,
        0.359_507_9,
        0.437_032,
        0.697_631_2,
        0.060_225_47,
        0.666_766_7,
        0.670_637_8,
        0.210_382_6,
        0.128_926_3,
        0.315_428_3,
        0.363_710_8,
        0.570_196_7,
        0.438_601_5,
        0.988_373_8,
        0.102_044_8,
        0.208_876_8,
        0.161_309_5,
        0.653_108_3,
        0.253_291_6,
        0.466_310_8,
        0.244_425_6,
        0.158_969_6,
        0.110_375_1,
        0.656_329_6,
        0.138_183,
        0.196_582_4,
        0.368_725_2,
        0.820_993_2,
        0.097_101_28,
        0.837_944_9,
        0.096_098_41,
        0.976_459_4,
        0.468_651_2,
        0.976_761_1,
        0.604_845_5,
        0.739_263_6,
        0.039_187_79,
        0.282_807,
        0.120_196_6,
        0.296_140_2,
        0.118_727_7,
        0.317_983_2,
        0.414_263,
        0.064_147_49,
        0.692_472_1,
        0.566_601_5,
        0.265_389_5,
        0.523_248_1,
        0.093_940_51,
        0.575_946_5,
        0.929_296_2,
        0.318_568_9,
        0.667_410_4,
        0.131_797_9,
        0.716_327_2,
        0.289_406_1,
        0.183_191_4,
        0.586_512_9,
        0.020_107_55,
        0.828_94,
        0.004_695_476,
        0.677_816_5,
        0.270_008,
        0.735_194,
        0.962_188_5,
        0.248_753_1,
        0.576_157_3,
        0.592_041_9,
        0.572_251_9,
        0.223_081_6,
        0.952_749,
        0.447_125_4,
        0.846_408_7,
        0.699_479_3,
        0.297_437,
        0.813_797_8,
        0.396_505_7,
        0.881_103_2,
        0.581_272_9,
        0.881_735_4,
        0.692_531_6,
        0.725_254_3,
        0.501_324_4,
        0.956_083_7,
        0.643_990_2,
        0.423_855,
        0.606_393_2,
        0.019_193_2,
        0.301_574_8,
        0.660_173_5,
        0.290_077_6,
        0.618_015_4,
        0.428_768_7,
        0.135_474_1,
        0.298_282_3,
        0.569_964_9,
        0.590_872_8,
        0.574_325_3,
        0.653_200_8,
        0.652_103_2,
        0.431_418_4,
        0.896_546_6,
        0.367_561_9,
        0.435_864_9,
        0.891_923_4,
        0.806_194,
        0.703_888_6,
        0.100_226_9,
        0.919_482_6,
        0.714_241_3,
        0.998_847,
        0.149_448_3,
        0.868_126,
        0.162_492_9,
        0.615_559_6,
        0.123_82,
        0.848_008_2,
        0.807_319,
        0.569_100_7,
        0.407_183_3,
        0.069_167,
        0.697_428_8,
        0.453_542_7,
        0.722_055_6,
        0.866_382_3,
        0.975_521_5,
        0.855_803_4,
        0.011_714_08,
        0.359_978,
        0.729_990_5,
        0.171_629_7,
        0.521_036_6,
        0.054_337_99,
        0.199_996_5,
        0.018_521_8,
        0.793_697_7,
        0.223_924_7,
        0.345_351_7,
        0.928_081_3,
        0.704_414_4,
        0.031_838_93,
        0.164_694_2,
        0.621_478_4,
        0.577_228_6,
        0.237_892_8,
        0.934_214,
        0.613_965_9,
        0.535_632_8,
        0.589_91,
        0.730_122,
        0.311_945,
        0.398_221_1,
        0.209_843_8,
        0.186_193,
        0.944_372_4,
        0.739_550_8,
        0.490_458_8,
        0.227_414_6,
        0.254_356_5,
        0.058_029_16,
        0.434_416_6,
        0.311_795_9,
        0.696_343_5,
        0.377_751_8,
        0.179_603_7,
        0.024_678_73,
        0.067_249_63,
        0.679_392_8,
        0.453_696_8,
        0.536_579_2,
        0.896_671_3,
    ];
    let targets = [
        2, 2, 0, 0, 2, 4, 0, 4, 3, 3, 0, 0, 3, 3, 0, 3, 0, 2, 1, 0, 4, 0, 3, 4, 4, 1, 0, 2, 4, 4,
        2, 4, 3, 2, 3, 0, 0, 0, 3, 4, 4, 2,
    ];
    let initializer = vec![
        float_tensor("x", &[3, 5, 2, 7], &scores),
        int_tensor("t", &[3, 2, 7], &targets),
    ];
    let attribute = vec![
        int_attribute("ignore_index", 2),
        str_attribute("reduction", b"mean"),
    ];
    let out = loss(&["x", "t"], attribute, initializer);
    assert_close!("sce 4d ii mean", out, [1.686_872], Vec::<u64>::new());
}

#[test]
fn second_output_is_the_log_softmax_of_the_scores() {
    // test_sce_mean_log_prob: output 1 is the axis-1 LogSoftmax of the scores
    let (inputs, initializer) = base(false);
    let mut outputs = run(&inputs, &["loss", "log_prob"], Vec::new(), initializer);
    assert_eq!(outputs.len(), 2, "two declared outputs");
    let (loss_name, loss_data, loss_shape) = outputs.remove(0);
    assert_eq!(loss_name, "loss", "the loss output name");
    assert_close!(
        "sce log_prob loss",
        (loss_data, loss_shape),
        [1.561_385],
        Vec::<u64>::new()
    );
    let (log_prob_name, log_prob_data, log_prob_shape) = outputs.remove(0);
    assert_eq!(log_prob_name, "log_prob", "the log_prob output name");
    assert_close!(
        "sce log_prob",
        (log_prob_data, log_prob_shape),
        [
            -1.632_154, -1.465_779, -1.578_205, -1.636_085, -1.757_313, -1.655_161, -1.863_468,
            -1.409_282, -1.337_393, -1.917_614, -1.434_633, -1.697_464, -1.658_314, -1.300_762,
            -2.155_323,
        ],
        vec![3, 5]
    );
}
