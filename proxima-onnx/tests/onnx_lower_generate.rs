//! The generation ops (`CumSum`, `CumProd`, `ConstantOfShape`, `Range`, `Trilu`, `EyeLike`, `Size`, `OneHot`) lowered through [`proxima_onnx::lower::lower_graph`] and
//! evaluated on the CPU backend. Expected values are the node tests'
//! (`test_cumsum_*`, decoded from their .pb files) written as literals; every
//! comparison goes through the shared `assert_close!`, which also asserts that
//! an altered expectation does not match. Element types come from inference,
//! so the cases spell no scalar type.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::{TypedBuffer, evaluate_named, evaluate_typed};
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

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

fn integer_tensor(name: &'static str, dims: &[i64], data: &[i64]) -> TensorProto<'static> {
    TensorProto {
        dims: dims.to_vec(),
        data_type: 7,
        int64_data: data.to_vec(),
        name,
        ..TensorProto::default()
    }
}

fn node(
    op_type: &'static str,
    input: &[&'static str],
    attribute: Vec<AttributeProto<'static>>,
) -> NodeProto<'static> {
    NodeProto {
        input: input.to_vec(),
        output: vec!["y"],
        op_type,
        name: op_type,
        attribute,
        ..NodeProto::default()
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
    nodes: Vec<NodeProto<'static>>,
    initializer: Vec<TensorProto<'static>>,
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    let graph = GraphProto {
        node: nodes,
        name: "generate_graph",
        initializer,
        output: vec![ValueInfoProto {
            name: "y",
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
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
        .expect("the lowered program evaluates on the cpu backend");
    let (data, _) = evaluated.get(output).expect("the graph output is present");
    Ok((data.to_vec(), lowered.graph_output_shapes[0].1.clone()))
}

fn shape_of<const RANK: usize>(dims: [i64; RANK]) -> Vec<u64> {
    dims.iter().map(|&extent| extent as u64).collect()
}

macro_rules! cumulative_case {
    ($name:ident, $op:expr, $dims:expr, $data:expr, $axis:expr, $attributes:expr, $expected:expr) => {
        #[test]
        fn $name() {
            let actual = run(
                vec![node($op, &["x", "axis"], $attributes)],
                vec![
                    float_tensor("x", &$dims, &$data),
                    integer_tensor("axis", &[], &[$axis]),
                ],
            )
            .expect("the cumulative node lowers");
            assert_close!($op, actual, $expected, shape_of($dims));
        }
    };
}

macro_rules! one_to_five {
    () => {
        [1.0, 2.0, 3.0, 4.0, 5.0]
    };
}

macro_rules! two_by_three {
    () => {
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    };
}

cumulative_case!(
    cumsum_1d_inclusive_forward,
    "CumSum",
    [5],
    one_to_five!(),
    0,
    vec![],
    [1.0, 3.0, 6.0, 10.0, 15.0]
);
cumulative_case!(
    cumsum_1d_exclusive_forward,
    "CumSum",
    [5],
    one_to_five!(),
    0,
    vec![int_attribute("exclusive", 1)],
    [0.0, 1.0, 3.0, 6.0, 10.0]
);
cumulative_case!(
    cumsum_1d_inclusive_reverse,
    "CumSum",
    [5],
    one_to_five!(),
    0,
    vec![int_attribute("reverse", 1)],
    [15.0, 14.0, 12.0, 9.0, 5.0]
);
cumulative_case!(
    cumsum_1d_exclusive_reverse,
    "CumSum",
    [5],
    one_to_five!(),
    0,
    vec![int_attribute("exclusive", 1), int_attribute("reverse", 1)],
    [14.0, 12.0, 9.0, 5.0, 0.0]
);
cumulative_case!(
    cumsum_2d_axis_0,
    "CumSum",
    [2, 3],
    two_by_three!(),
    0,
    vec![],
    [1.0, 2.0, 3.0, 5.0, 7.0, 9.0]
);
cumulative_case!(
    cumsum_2d_axis_1,
    "CumSum",
    [2, 3],
    two_by_three!(),
    1,
    vec![],
    [1.0, 3.0, 6.0, 4.0, 9.0, 15.0]
);
cumulative_case!(
    cumsum_2d_negative_axis,
    "CumSum",
    [2, 3],
    two_by_three!(),
    -1,
    vec![],
    [1.0, 3.0, 6.0, 4.0, 9.0, 15.0]
);
cumulative_case!(
    cumsum_2d_axis_0_exclusive_reverse,
    "CumSum",
    [2, 3],
    two_by_three!(),
    0,
    vec![int_attribute("exclusive", 1), int_attribute("reverse", 1)],
    [4.0, 5.0, 6.0, 0.0, 0.0, 0.0]
);

#[test]
fn cumsum_without_a_lower_time_axis_names_the_input() {
    let error = run(
        vec![node("CumSum", &["x", "axis"], vec![])],
        vec![float_tensor("x", &[3], &[1.0, 2.0, 3.0])],
    )
    .expect_err("axis is not a lower-time constant");
    assert!(error.to_string().contains("CumSum"), "{error}");
}

fn value_attribute(data: &[ConstantLiteral], data_type: i64) -> AttributeProto<'static> {
    AttributeProto {
        name: "value",
        t: Some(TensorProto {
            dims: vec![1],
            data_type: data_type
                .try_into()
                .expect("an onnx element type fits the field"),
            float_data: data.to_vec(),
            ..TensorProto::default()
        }),
        ..AttributeProto::default()
    }
}

fn constant_of_shape(
    attribute: Vec<AttributeProto<'static>>,
    extents: &[i64],
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    run(
        vec![node("ConstantOfShape", &["shape"], attribute)],
        vec![integer_tensor("shape", &[extents.len() as i64], extents)],
    )
}

#[test]
fn constant_of_shape_ones_fills_the_node_test_shape() {
    let actual = constant_of_shape(vec![value_attribute(&[1.0], 1)], &[4, 3, 2])
        .expect("a real value lowers");
    assert_close!("ConstantOfShape", actual, [1.0; 24], vec![4, 3, 2]);
}

#[test]
fn constant_of_shape_without_a_value_attribute_is_zero() {
    let actual = constant_of_shape(vec![], &[2, 3]).expect("the default value lowers");
    assert_close!(
        "ConstantOfShape",
        actual,
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![2, 3]
    );
}

fn integer_value_attribute(fill: i32) -> AttributeProto<'static> {
    AttributeProto {
        name: "value",
        t: Some(TensorProto {
            dims: vec![1],
            data_type: 6,
            int32_data: vec![fill],
            ..TensorProto::default()
        }),
        ..AttributeProto::default()
    }
}

#[test]
fn constant_of_shape_with_an_integer_value_folds_to_that_integer() {
    let actual = constant_of_shape(vec![integer_value_attribute(3)], &[2, 3])
        .expect("an integer fill over a lower-time shape folds");
    assert_close!("ConstantOfShape", actual, [3.0; 6], vec![2, 3]);
    let altered = constant_of_shape(vec![integer_value_attribute(4)], &[2, 3])
        .expect("the altered fill folds too");
    assert_ne!(altered.0, vec![3.0; 6], "control: the fill value is kept");
}

#[test]
fn constant_of_shape_rejects_a_negative_extent() {
    let error = constant_of_shape(vec![], &[2, -1]).expect_err("a negative extent is not a shape");
    assert!(error.to_string().contains("negative extent -1"), "{error}");
}

fn range(
    start: ConstantLiteral,
    limit: ConstantLiteral,
    delta: ConstantLiteral,
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    run(
        vec![node("Range", &["start", "limit", "delta"], vec![])],
        vec![
            float_tensor("start", &[], &[start]),
            float_tensor("limit", &[], &[limit]),
            float_tensor("delta", &[], &[delta]),
        ],
    )
}

macro_rules! range_case {
    ($name:ident, ($start:expr, $limit:expr, $delta:expr), $expected:expr) => {
        #[test]
        fn $name() {
            let actual = range($start, $limit, $delta).expect("the range lowers");
            let length = $expected.len() as u64;
            assert_close!("Range", actual, $expected, vec![length]);
        }
    };
}

range_case!(
    range_positive_delta_matches_the_node_test,
    (1.0, 5.0, 2.0),
    [1.0, 3.0]
);
range_case!(
    range_negative_delta_counts_down,
    (10.0, 6.0, -3.0),
    [10.0, 7.0]
);
range_case!(
    range_with_an_inexact_step_rounds_the_length_up,
    (0.0, 1.0, 0.4),
    [0.0, 0.4, 0.8]
);
range_case!(
    range_exact_step_excludes_the_limit,
    (0.0, 4.0, 1.0),
    [0.0, 1.0, 2.0, 3.0]
);

#[test]
fn range_with_the_limit_behind_the_start_is_empty() {
    let (data, shape) = range(5.0, 1.0, 1.0).expect("an empty range lowers");
    assert!(data.is_empty());
    assert_eq!(shape, vec![0]);
}

#[test]
fn range_with_a_zero_delta_names_the_input() {
    let error = range(0.0, 3.0, 0.0).expect_err("a zero delta never reaches the limit");
    assert!(error.to_string().contains("delta (input 2)"), "{error}");
}

fn range_graph(start: TensorProto<'static>) -> GraphProto<'static> {
    GraphProto {
        node: vec![node("Range", &["start", "limit", "delta"], vec![])],
        name: "range_dtype_graph",
        initializer: vec![
            start,
            integer_tensor("limit", &[], &[5]),
            integer_tensor("delta", &[], &[2]),
        ],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn range_output_dtype(start: TensorProto<'static>) -> proxima_numeric::DType {
    let lowered = lower_graph(&range_graph(start)).expect("the range lowers");
    let output = lowered.graph_outputs[0].1;
    lowered.program[output.0 as usize].dtype()
}

#[test]
fn range_with_an_int64_start_is_typed_like_its_start() {
    let dtype = range_output_dtype(integer_tensor("start", &[], &[1]));
    assert!(dtype.is_integer(), "{dtype:?}");
    assert!(!dtype.is_float(), "{dtype:?}");
}

#[test]
#[should_panic(expected = "expected a real type")]
fn range_with_an_int64_start_is_not_real_valued() {
    let dtype = range_output_dtype(integer_tensor("start", &[], &[1]));
    assert!(dtype.is_float(), "expected a real type, got {dtype:?}");
}

#[test]
fn range_with_a_real_start_is_real_valued() {
    let dtype = range_output_dtype(float_tensor("start", &[], &[1.0]));
    assert!(dtype.is_float(), "{dtype:?}");
}

#[test]
fn range_with_an_int64_start_is_held_exact_by_the_untyped_evaluator() {
    let lowered =
        lower_graph(&range_graph(integer_tensor("start", &[], &[1]))).expect("the range lowers");
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &[], &[output])
        .expect("the untyped evaluator holds an integer range in its own row");
    let (buffer, _) = evaluated.get_typed(output).expect("the output is held");
    assert_eq!(buffer.to_words(), Some(vec![1.0, 3.0]));
    assert_ne!(buffer.to_words(), Some(vec![1.0, 2.0]));
}

#[test]
fn range_with_an_int64_start_evaluates_typed_to_the_integer_sequence() {
    let lowered =
        lower_graph(&range_graph(integer_tensor("start", &[], &[1]))).expect("the range lowers");
    let output = lowered.graph_outputs[0].1;
    let rows = evaluate_typed(&lowered.program, &[], &[], &[output])
        .expect("an integer range evaluates on the typed evaluator");
    let (_, shape, buffer) = rows.into_iter().next().expect("the output row is present");
    assert_eq!(shape, vec![2]);
    assert_eq!(buffer, TypedBuffer::Int32(vec![1, 3]));
}

#[test]
fn range_with_a_start_of_no_recorded_type_names_the_input() {
    let folded = |op_type, input: &[&'static str], output, attribute| NodeProto {
        input: input.to_vec(),
        output: vec![output],
        op_type,
        name: op_type,
        attribute,
        ..NodeProto::default()
    };
    let mut graph = range_graph(float_tensor("x", &[3], &[1.0, 2.0, 3.0]));
    let concat = folded(
        "Concat",
        &["extents", "extents"],
        "start",
        vec![int_attribute("axis", 0)],
    );
    graph.node.insert(0, concat);
    graph
        .node
        .insert(0, folded("Shape", &["x"], "extents", vec![]));
    let error = lower_graph(&graph).expect_err("a folded concat carries no element type");
    assert!(error.to_string().contains("\"start\""), "{error}");
    assert!(error.to_string().contains("element type"), "{error}");
}

macro_rules! trilu_case {
    ($name:ident, $dims:expr, $data:expr, $k:expr, $attributes:expr, $expected:expr) => {
        #[test]
        fn $name() {
            let actual = run(
                vec![node("Trilu", &["x", "k"], $attributes)],
                vec![
                    float_tensor("x", &$dims, &$data),
                    integer_tensor("k", &[], &[$k]),
                ],
            )
            .expect("the triangle lowers");
            assert_close!("Trilu", actual, $expected, shape_of($dims));
        }
    };
}

// test_triu_pos and its siblings: a 4x5 matrix of small whole numbers
macro_rules! node_test_matrix {
    () => {
        [
            5.0, 0.0, 3.0, 3.0, 7.0, 9.0, 3.0, 5.0, 2.0, 4.0, 7.0, 6.0, 8.0, 8.0, 1.0, 6.0, 7.0,
            7.0, 8.0, 1.0,
        ]
    };
}

trilu_case!(
    triu_positive_k_matches_the_node_test,
    [4, 5],
    node_test_matrix!(),
    2,
    vec![],
    [
        0.0, 0.0, 3.0, 3.0, 7.0, 0.0, 0.0, 0.0, 2.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        0.0, 0.0
    ]
);
trilu_case!(
    triu_negative_k_matches_the_node_test,
    [4, 5],
    node_test_matrix!(),
    -1,
    vec![],
    [
        5.0, 0.0, 3.0, 3.0, 7.0, 9.0, 3.0, 5.0, 2.0, 4.0, 0.0, 6.0, 8.0, 8.0, 1.0, 0.0, 0.0, 7.0,
        8.0, 1.0
    ]
);
trilu_case!(
    triu_zero_k_keeps_the_diagonal,
    [4, 5],
    node_test_matrix!(),
    0,
    vec![],
    [
        5.0, 0.0, 3.0, 3.0, 7.0, 0.0, 3.0, 5.0, 2.0, 4.0, 0.0, 0.0, 8.0, 8.0, 1.0, 0.0, 0.0, 0.0,
        8.0, 1.0
    ]
);
trilu_case!(
    triu_k_beyond_the_extent_is_all_zero,
    [4, 5],
    node_test_matrix!(),
    6,
    vec![],
    [0.0; 20]
);
trilu_case!(
    tril_negative_k_matches_the_node_test,
    [4, 5],
    node_test_matrix!(),
    -1,
    vec![int_attribute("upper", 0)],
    [
        0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0, 7.0, 6.0, 0.0, 0.0, 0.0, 6.0, 7.0, 7.0,
        0.0, 0.0
    ]
);
trilu_case!(
    tril_positive_k_matches_the_node_test,
    [4, 5],
    node_test_matrix!(),
    2,
    vec![int_attribute("upper", 0)],
    [
        5.0, 0.0, 3.0, 0.0, 0.0, 9.0, 3.0, 5.0, 2.0, 0.0, 7.0, 6.0, 8.0, 8.0, 1.0, 6.0, 7.0, 7.0,
        8.0, 1.0
    ]
);
trilu_case!(
    tril_zero_k_keeps_the_diagonal,
    [4, 5],
    node_test_matrix!(),
    0,
    vec![int_attribute("upper", 0)],
    [
        5.0, 0.0, 0.0, 0.0, 0.0, 9.0, 3.0, 0.0, 0.0, 0.0, 7.0, 6.0, 8.0, 0.0, 0.0, 6.0, 7.0, 7.0,
        8.0, 0.0
    ]
);
trilu_case!(
    tril_k_beyond_the_extent_is_all_zero,
    [4, 5],
    node_test_matrix!(),
    -7,
    vec![int_attribute("upper", 0)],
    [0.0; 20]
);
trilu_case!(
    triu_batches_over_the_leading_axis,
    [2, 2, 2],
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    0,
    vec![],
    [1.0, 2.0, 0.0, 4.0, 5.0, 6.0, 0.0, 8.0]
);

fn eye_like(
    attribute: Vec<AttributeProto<'static>>,
    dims: &[i64],
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    let count = dims.iter().product::<i64>() as usize;
    run(
        vec![node("EyeLike", &["x"], attribute)],
        vec![float_tensor("x", dims, &vec![0.0; count])],
    )
}

macro_rules! eye_like_case {
    ($name:ident, $attributes:expr, $expected:expr) => {
        #[test]
        fn $name() {
            let actual = eye_like($attributes, &[4, 5]).expect("the identity lowers");
            assert_close!("EyeLike", actual, $expected, vec![4, 5]);
        }
    };
}

eye_like_case!(
    eye_like_main_diagonal,
    vec![],
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        1.0, 0.0
    ]
);
eye_like_case!(
    eye_like_populate_off_main_diagonal,
    vec![int_attribute("k", 1), int_attribute("dtype", 1)],
    [
        0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 1.0
    ]
);
eye_like_case!(
    eye_like_negative_k,
    vec![int_attribute("k", -2)],
    [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        0.0, 0.0
    ]
);
eye_like_case!(
    eye_like_k_beyond_the_extent_is_all_zero,
    vec![int_attribute("k", 9)],
    [0.0; 20]
);

#[test]
fn eye_like_with_an_integer_dtype_names_proximaonnx_5() {
    let error = eye_like(vec![int_attribute("dtype", 7)], &[2, 2])
        .expect_err("an integer dtype waits for ticket 5");
    assert!(error.to_string().contains("PROXIMAONNX-5"), "{error}");
}

macro_rules! size_case {
    ($name:ident, $dims:expr, $expected:expr) => {
        #[test]
        fn $name() {
            let count: i64 = $dims.iter().product();
            let actual = run(
                vec![node("Size", &["x"], vec![])],
                vec![float_tensor("x", &$dims, &vec![0.0; count as usize])],
            )
            .expect("the element count lowers");
            assert_close!("Size", actual, [$expected], Vec::<u64>::new());
        }
    };
}

size_case!(size_of_the_node_test_example, [2, 3], 6.0);
size_case!(size_of_a_rank_three_tensor, [3, 4, 5], 60.0);

#[test]
fn size_read_as_data_materializes_a_scalar() {
    let size = NodeProto {
        output: vec!["count"],
        ..node("Size", &["w"], vec![])
    };
    let add = NodeProto {
        input: vec!["x", "count"],
        ..node("Add", &[], vec![])
    };
    let actual = run(
        vec![size, add],
        vec![
            float_tensor("w", &[2, 3], &[0.0; 6]),
            float_tensor("x", &[2], &[1.0, 2.0]),
        ],
    )
    .expect("the element count reads as data");
    assert_close!("Size as data", actual, [7.0, 8.0], vec![2]);
}

macro_rules! one_hot_case {
    ($name:ident, $indices_dims:expr, $indices:expr, $axis:expr, $shape:expr, $expected:expr) => {
        #[test]
        fn $name() {
            let actual = run(
                vec![node(
                    "OneHot",
                    &["indices", "depth", "values"],
                    vec![int_attribute("axis", $axis)],
                )],
                vec![
                    float_tensor("indices", &$indices_dims, &$indices),
                    float_tensor("depth", &[], &[10.0]),
                    float_tensor("values", &[2], &[1.0, 3.0]),
                ],
            )
            .expect("the one-hot lowers");
            assert_close!("OneHot", actual, $expected, $shape);
        }
    };
}

// the hit position of each row, off = 1 and on = 3 over a depth of ten
fn hit_rows(hits: &[usize]) -> Vec<ConstantLiteral> {
    hits.iter()
        .flat_map(|&hit| (0..10).map(move |position| if position == hit { 3.0 } else { 1.0 }))
        .collect()
}

one_hot_case!(
    one_hot_negative_indices_wrap_by_depth,
    [3],
    [0.0, -7.0, -8.0],
    1,
    vec![3, 10],
    hit_rows(&[0, 3, 2])
);
one_hot_case!(
    one_hot_an_index_beyond_depth_is_all_off,
    [1],
    [12.0],
    -1,
    vec![1, 10],
    [1.0; 10]
);

// `len` elements of off = 1, with on = 3 at each flat offset in `hits`
fn with_hits(len: usize, hits: &[usize]) -> Vec<ConstantLiteral> {
    (0..len)
        .map(|offset| if hits.contains(&offset) { 3.0 } else { 1.0 })
        .collect()
}

// test_onehot_with_axis: indices [[1, 9], [2, 4]]; flat offset (i * 10 + position) * 2 + j
one_hot_case!(
    one_hot_with_axis_one_matches_the_node_test,
    [2, 2],
    [1.0, 9.0, 2.0, 4.0],
    1,
    vec![2, 10, 2],
    with_hits(40, &[2, 19, 24, 29])
);
// the same indices with the depth axis first: flat offset (position * 2 + i) * 2 + j
one_hot_case!(
    one_hot_axis_zero_puts_depth_first,
    [2, 2],
    [1.0, 9.0, 2.0, 4.0],
    0,
    vec![10, 2, 2],
    with_hits(40, &[4, 10, 19, 37])
);

fn one_hot_graph(values: TensorProto<'static>) -> GraphProto<'static> {
    GraphProto {
        node: vec![node("OneHot", &["indices", "depth", "values"], vec![])],
        name: "one_hot_dtype_graph",
        initializer: vec![
            float_tensor("indices", &[2], &[1.0, 3.0]),
            integer_tensor("depth", &[], &[4]),
            values,
        ],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn one_hot_output_dtype(values: TensorProto<'static>) -> proxima_numeric::DType {
    let lowered = lower_graph(&one_hot_graph(values)).expect("the one-hot lowers");
    let output = lowered.graph_outputs[0].1;
    lowered.program[output.0 as usize].dtype()
}

#[test]
fn one_hot_with_int64_values_is_typed_like_its_values() {
    let dtype = one_hot_output_dtype(integer_tensor("values", &[2], &[0, 1]));
    assert!(dtype.is_integer(), "{dtype:?}");
    assert!(!dtype.is_float(), "{dtype:?}");
}

#[test]
#[should_panic(expected = "expected a real type")]
fn one_hot_with_int64_values_is_not_real_valued() {
    let dtype = one_hot_output_dtype(integer_tensor("values", &[2], &[0, 1]));
    assert!(dtype.is_float(), "expected a real type, got {dtype:?}");
}

#[test]
fn one_hot_with_real_values_is_real_valued() {
    let dtype = one_hot_output_dtype(float_tensor("values", &[2], &[0.0, 1.0]));
    assert!(dtype.is_float(), "{dtype:?}");
}

#[test]
fn one_hot_with_int64_values_is_held_exact_by_the_untyped_evaluator() {
    let lowered = lower_graph(&one_hot_graph(integer_tensor("values", &[2], &[0, 1])))
        .expect("the one-hot lowers");
    let output = lowered.graph_outputs[0].1;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
        .expect("the untyped evaluator holds an integer one-hot in its own row");
    let (buffer, _) = evaluated.get_typed(output).expect("the output is held");
    let words = buffer.to_words().expect("the integer row reads its words");
    assert!(words.contains(&1.0), "{words:?}");
    assert!(
        words.iter().all(|&word| word == 0.0 || word == 1.0),
        "{words:?}"
    );
    assert!(!words.contains(&2.0), "{words:?}");
}

cumulative_case!(
    cumprod_1d_inclusive_forward,
    "CumProd",
    [5],
    one_to_five!(),
    0,
    vec![],
    [1.0, 2.0, 6.0, 24.0, 120.0]
);
cumulative_case!(
    cumprod_1d_exclusive_forward,
    "CumProd",
    [5],
    one_to_five!(),
    0,
    vec![int_attribute("exclusive", 1)],
    [1.0, 1.0, 2.0, 6.0, 24.0]
);
cumulative_case!(
    cumprod_1d_inclusive_reverse,
    "CumProd",
    [5],
    one_to_five!(),
    0,
    vec![int_attribute("reverse", 1)],
    [120.0, 120.0, 60.0, 20.0, 5.0]
);
cumulative_case!(
    cumprod_1d_exclusive_reverse,
    "CumProd",
    [5],
    one_to_five!(),
    0,
    vec![int_attribute("exclusive", 1), int_attribute("reverse", 1)],
    [120.0, 60.0, 20.0, 5.0, 1.0]
);
cumulative_case!(
    cumprod_2d_axis_0,
    "CumProd",
    [2, 3],
    two_by_three!(),
    0,
    vec![],
    [1.0, 2.0, 3.0, 4.0, 10.0, 18.0]
);
cumulative_case!(
    cumprod_2d_axis_1,
    "CumProd",
    [2, 3],
    two_by_three!(),
    1,
    vec![],
    [1.0, 2.0, 6.0, 4.0, 20.0, 120.0]
);
cumulative_case!(
    cumprod_2d_negative_axis,
    "CumProd",
    [2, 3],
    two_by_three!(),
    -1,
    vec![],
    [1.0, 2.0, 6.0, 4.0, 20.0, 120.0]
);
