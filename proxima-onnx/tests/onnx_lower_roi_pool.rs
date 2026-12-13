//! `MaxRoiPool` lowered through [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU
//! backend. The expected words are worked by hand from onnxruntime's `roi_pool.cc` (the ONNX
//! reference has no op file and no node test); every input is a small integer or a dyadic
//! fraction, so each intermediate is exact. Each value case ends with a control: the expected
//! words with one bit altered must not equal the output.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

const REAL_TYPE: i32 = 1;
const INTEGER_TYPE: i32 = 6;

struct Case {
    dims: Vec<i64>,
    data: Vec<ConstantLiteral>,
    data_type: i32,
    rois: Vec<ConstantLiteral>,
    roi_columns: i64,
    pooled: Vec<i64>,
    scale: ConstantLiteral,
}

fn ramp(count: usize) -> Vec<ConstantLiteral> {
    (0..count).map(|index| index as ConstantLiteral).collect()
}

fn ramp_case(side: i64, rois: [ConstantLiteral; 5]) -> Case {
    Case {
        dims: vec![1, 1, side, side],
        data: ramp((side * side) as usize),
        data_type: REAL_TYPE,
        rois: rois.to_vec(),
        roi_columns: 5,
        pooled: vec![2, 2],
        scale: 1.0,
    }
}

fn tensor<'a>(
    name: &'a str,
    dims: Vec<i64>,
    values: &[ConstantLiteral],
    data_type: i32,
) -> TensorProto<'a> {
    let mut proto = TensorProto {
        dims,
        data_type,
        name,
        ..TensorProto::default()
    };
    if data_type == INTEGER_TYPE {
        proto.int32_data = values.iter().map(|&value| value as i32).collect();
    } else {
        proto.float_data = values.to_vec();
    }
    proto
}

fn graph(case: &Case) -> GraphProto<'_> {
    let attribute = vec![
        AttributeProto {
            name: "pooled_shape",
            ints: case.pooled.clone(),
            ..AttributeProto::default()
        },
        AttributeProto {
            name: "spatial_scale",
            f: case.scale,
            ..AttributeProto::default()
        },
    ];
    let node = NodeProto {
        input: vec!["X", "rois"],
        output: vec!["Y"],
        op_type: "MaxRoiPool",
        name: "roi_pool",
        attribute,
        ..NodeProto::default()
    };
    let roi_count = case.rois.len() as i64 / case.roi_columns;
    GraphProto {
        node: vec![node],
        name: "roi_pool_graph",
        initializer: vec![
            tensor("X", case.dims.clone(), &case.data, case.data_type),
            tensor(
                "rois",
                vec![roi_count, case.roi_columns],
                &case.rois,
                REAL_TYPE,
            ),
        ],
        output: vec![ValueInfoProto {
            name: "Y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn run(case: &Case) -> (Vec<u32>, Vec<u64>) {
    let lowered = lower_graph(&graph(case)).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output_node = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output_node])
        .expect("the lowered program evaluates on the cpu backend");
    let data = evaluated
        .get(output_node)
        .expect("the pooled output is present")
        .0;
    let words = data.iter().map(|value| value.to_bits()).collect();
    (words, lowered.graph_output_shapes[0].1.clone())
}

fn refusal(case: &Case) -> String {
    let Err(error) = lower_graph(&graph(case)) else {
        panic!("the node lowers but should be refused");
    };
    error.to_string()
}

fn assert_words(label: &str, case: &Case, shape: &[u64], expected: &[u32]) {
    let (words, out_shape) = run(case);
    assert_eq!(out_shape, shape, "{label}: output shape");
    assert_eq!(words, expected, "{label}: output words");
    let mut altered = expected.to_vec();
    altered[0] ^= 1;
    assert_ne!(
        words, altered,
        "{label}: the altered control must not match"
    );
}

// roi_pool.cc:37-84 with start (1,0), end (3,2): 3x3 roi, bins 1.5, windows h [0,2) [1,3), w [1,3) [2,4)
#[test]
fn unit_scale_roi_takes_the_max_of_each_overlapping_bin() {
    let case = ramp_case(4, [0.0, 1.0, 0.0, 3.0, 2.0]);
    let expected = [0x40C0_0000, 0x40E0_0000, 0x4120_0000, 0x4130_0000];
    assert_words("202-A", &case, &[1, 1, 2, 2], &expected);
}

// roi_pool.cc:38-41 std::round: 2.5 -> 3 and 4.5 -> 5 (half away), so the roi is 4x4 and the bins 2.0
#[test]
fn half_scale_rounds_ties_away_from_zero() {
    let mut case = ramp_case(8, [0.0, 5.0, 3.0, 11.0, 9.0]);
    case.scale = 0.5;
    let expected = [0x41E0_0000, 0x41F0_0000, 0x4230_0000, 0x4238_0000];
    assert_words("202-B", &case, &[1, 1, 2, 2], &expected);
}

// ties to even would give start (2,2), end (6,4): a 3x5 roi, whose maxima are 28 30 36 38
#[test]
fn half_scale_result_rejects_the_ties_to_even_words() {
    let mut case = ramp_case(8, [0.0, 5.0, 3.0, 11.0, 9.0]);
    case.scale = 0.5;
    let even_words = vec![0x41E0_0000, 0x41F0_0000, 0x4210_0000, 0x4218_0000];
    let (words, _) = run(&case);
    assert_ne!(words, even_words, "ties to even must not be the result");
}

// roi_pool.cc:68-77: the w window of pw=1 clips to (4,4) and is empty, so the cell is 0 not lowest()
#[test]
fn roi_past_the_edge_gives_zero_for_the_empty_bins() {
    let case = ramp_case(4, [0.0, 2.0, 1.0, 5.0, 4.0]);
    let expected = [0x4130_0000, 0, 0x4170_0000, 0];
    assert_words("202-C", &case, &[1, 1, 2, 2], &expected);
}

// roi_pool.cc:37,54: roi 0 reads batch 1 and roi 1 reads batch 0; channel planes advance at :88
#[test]
fn rois_pick_their_batch_and_pool_every_channel() {
    let case = Case {
        dims: vec![2, 2, 2, 2],
        data: vec![
            1.0, 5.0, 3.0, 2.0, 0.0, -1.0, -2.0, -3.0, 10.0, 20.0, 30.0, 40.0, -5.0, -6.0, -7.0,
            -8.0,
        ],
        data_type: REAL_TYPE,
        rois: vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        roi_columns: 5,
        pooled: vec![1, 1],
        scale: 1.0,
    };
    let expected = [0x4220_0000, 0xC0A0_0000, 0x3F80_0000, 0];
    assert_words("202-D", &case, &[2, 2, 1, 1], &expected);
}

// roi_pool.cc:11 registers one real element type only; the integer X is refused naming it
#[test]
fn an_integer_x_is_refused_naming_it_while_the_real_x_lowers() {
    let mut case = ramp_case(2, [0.0, 0.0, 0.0, 1.0, 1.0]);
    case.data_type = INTEGER_TYPE;
    let message = refusal(&case);
    for word in ["MaxRoiPool", "X", "floating-point", "Int32"] {
        assert!(message.contains(word), "{word}: {message}");
    }
    case.data_type = REAL_TYPE;
    assert!(lower_graph(&graph(&case)).is_ok(), "the real X lowers");
}

#[test]
fn a_zero_pooled_extent_is_refused_naming_it() {
    let mut case = ramp_case(4, [0.0, 0.0, 0.0, 1.0, 1.0]);
    case.pooled = vec![0, 2];
    let message = refusal(&case);
    assert!(message.contains("pooled_shape"), "{message}");
}

#[test]
fn a_non_positive_spatial_scale_is_refused_naming_it() {
    let mut case = ramp_case(4, [0.0, 0.0, 0.0, 1.0, 1.0]);
    case.scale = 0.0;
    let message = refusal(&case);
    assert!(message.contains("spatial_scale"), "{message}");
}

#[test]
fn rois_without_five_columns_are_refused_naming_the_shape() {
    let mut case = ramp_case(4, [0.0; 5]);
    case.rois = vec![0.0, 0.0, 0.0, 1.0];
    case.roi_columns = 4;
    let message = refusal(&case);
    assert!(message.contains("[R, 5]"), "{message}");
}
