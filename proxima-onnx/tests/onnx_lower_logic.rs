//! `Less`, `LessOrEqual`, `GreaterOrEqual`, `And`, `Or`, `Xor`, `Not`,
//! `IsNaN`, `IsInf` and `Sign` lowered through
//! [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU backend.
//! Expected values are the spec's 0/1 (and for `Sign`, -1/0/1) results written
//! as literals; each case also asserts that an altered expectation fails.
//! Element types come from inference, so the cases spell no scalar type.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::evaluate_named;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

macro_rules! infinity {
    () => {
        1.0 / 0.0
    };
}

macro_rules! not_a_number {
    () => {
        (1.0 / 0.0) + (-1.0 / 0.0)
    };
}

macro_rules! tensor {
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

macro_rules! evaluate {
    ($nodes:expr, $initializer:expr) => {{
        let graph = GraphProto {
            node: $nodes,
            name: "logic_graph",
            initializer: $initializer,
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };
        let lowered = lower_graph(&graph).expect("the node lowers");
        let named: Vec<(&str, &[_])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("the lowered program evaluates on the cpu backend");
        let (data, shape) = evaluated.get(output).expect("the graph output is present");
        (data.to_vec(), shape.to_vec())
    }};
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

// assert_close reads a NaN difference as zero, so NaN positions are compared on their own
fn nan_positions<Lane: PartialOrd>(lanes: &[Lane]) -> Vec<bool> {
    lanes
        .iter()
        .map(|lane| lane.partial_cmp(lane).is_none())
        .collect()
}

macro_rules! assert_nan_positions {
    ($label:expr, $actual:expr, $expected:expr) => {
        assert_eq!(
            nan_positions(&$actual),
            nan_positions(&$expected),
            "{}: NaN positions",
            $label
        );
    };
}

macro_rules! binary_case {
    ($name:ident, $op:literal, ($lhs_dims:expr, $lhs:expr), ($rhs_dims:expr, $rhs:expr), $shape:expr, $expected:expr) => {
        #[test]
        fn $name() {
            let nodes = vec![node($op, &["a", "b"], Vec::new())];
            let (actual, shape) = evaluate!(
                nodes,
                vec![tensor!("a", $lhs_dims, $lhs), tensor!("b", $rhs_dims, $rhs)]
            );

            let expected = $expected;
            assert_nan_positions!($op, actual, expected);
            assert_close!($op, (actual, shape), expected, $shape);
        }
    };
}

// ties, a negative zero against a zero, and ordered pairs
binary_case!(
    onnx_lower_logic_less_ordered_pairs_and_negative_zero,
    "Less",
    ([4], [1.0, 2.0, 3.0, -0.0]),
    ([4], [2.0, 2.0, 1.0, 0.0]),
    vec![4],
    [1.0, 0.0, 0.0, 0.0]
);

// a NaN operand on either side gives 0
binary_case!(
    onnx_lower_logic_less_nan_operand_gives_zero,
    "Less",
    ([3], [not_a_number!(), 1.0, not_a_number!()]),
    ([3], [1.0, not_a_number!(), not_a_number!()]),
    vec![3],
    [0.0, 0.0, 0.0]
);

binary_case!(
    onnx_lower_logic_less_infinities_order_at_the_ends,
    "Less",
    ([4], [-infinity!(), infinity!(), infinity!(), 1.0]),
    ([4], [1.0, infinity!(), -infinity!(), infinity!()]),
    vec![4],
    [1.0, 0.0, 0.0, 1.0]
);

// [2, 3] against [3]: the row vector broadcasts down both rows
binary_case!(
    onnx_lower_logic_less_broadcasts_a_row,
    "Less",
    ([2, 3], [1.0, 5.0, 3.0, 4.0, 2.0, 6.0]),
    ([3], [2.0, 4.0, 3.0]),
    vec![2, 3],
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
);

// ties, a negative zero against a zero, and ordered pairs
binary_case!(
    onnx_lower_logic_less_or_equal_ordered_pairs_and_negative_zero,
    "LessOrEqual",
    ([4], [1.0, 2.0, 3.0, -0.0]),
    ([4], [2.0, 2.0, 1.0, 0.0]),
    vec![4],
    [1.0, 1.0, 0.0, 1.0]
);

// a NaN operand on either side gives 0
binary_case!(
    onnx_lower_logic_less_or_equal_nan_operand_gives_zero,
    "LessOrEqual",
    ([3], [not_a_number!(), 1.0, not_a_number!()]),
    ([3], [1.0, not_a_number!(), not_a_number!()]),
    vec![3],
    [0.0, 0.0, 0.0]
);

binary_case!(
    onnx_lower_logic_less_or_equal_infinities_order_at_the_ends,
    "LessOrEqual",
    ([4], [-infinity!(), infinity!(), infinity!(), 1.0]),
    ([4], [1.0, infinity!(), -infinity!(), infinity!()]),
    vec![4],
    [1.0, 1.0, 0.0, 1.0]
);

// [2, 3] against [3]: the row vector broadcasts down both rows
binary_case!(
    onnx_lower_logic_less_or_equal_broadcasts_a_row,
    "LessOrEqual",
    ([2, 3], [1.0, 5.0, 3.0, 4.0, 2.0, 6.0]),
    ([3], [2.0, 4.0, 3.0]),
    vec![2, 3],
    [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
);

// ties, a negative zero against a zero, and ordered pairs
binary_case!(
    onnx_lower_logic_greater_or_equal_ordered_pairs_and_negative_zero,
    "GreaterOrEqual",
    ([4], [1.0, 2.0, 3.0, -0.0]),
    ([4], [2.0, 2.0, 1.0, 0.0]),
    vec![4],
    [0.0, 1.0, 1.0, 1.0]
);

// a NaN operand on either side gives 0
binary_case!(
    onnx_lower_logic_greater_or_equal_nan_operand_gives_zero,
    "GreaterOrEqual",
    ([3], [not_a_number!(), 1.0, not_a_number!()]),
    ([3], [1.0, not_a_number!(), not_a_number!()]),
    vec![3],
    [0.0, 0.0, 0.0]
);

binary_case!(
    onnx_lower_logic_greater_or_equal_infinities_order_at_the_ends,
    "GreaterOrEqual",
    ([4], [-infinity!(), infinity!(), infinity!(), 1.0]),
    ([4], [1.0, infinity!(), -infinity!(), infinity!()]),
    vec![4],
    [0.0, 1.0, 1.0, 0.0]
);

// [2, 3] against [3]: the row vector broadcasts down both rows
binary_case!(
    onnx_lower_logic_greater_or_equal_broadcasts_a_row,
    "GreaterOrEqual",
    ([2, 3], [1.0, 5.0, 3.0, 4.0, 2.0, 6.0]),
    ([3], [2.0, 4.0, 3.0]),
    vec![2, 3],
    [0.0, 1.0, 1.0, 1.0, 0.0, 1.0]
);

// the four 0/1 combinations of two inputs
binary_case!(
    onnx_lower_logic_and_truth_table,
    "And",
    ([4], [0.0, 0.0, 1.0, 1.0]),
    ([4], [0.0, 1.0, 0.0, 1.0]),
    vec![4],
    [0.0, 0.0, 0.0, 1.0]
);

// a negative zero is false
binary_case!(
    onnx_lower_logic_and_negative_zero_is_false,
    "And",
    ([3], [-0.0, 1.0, -0.0]),
    ([3], [0.0, 0.0, 1.0]),
    vec![3],
    [0.0, 0.0, 0.0]
);

// [2, 3] against [3]: the row vector broadcasts down both rows
binary_case!(
    onnx_lower_logic_and_broadcasts_a_row,
    "And",
    ([2, 3], [1.0, 0.0, 1.0, 1.0, 1.0, 0.0]),
    ([3], [1.0, 1.0, 0.0]),
    vec![2, 3],
    [1.0, 0.0, 0.0, 1.0, 1.0, 0.0]
);

// the four 0/1 combinations of two inputs
binary_case!(
    onnx_lower_logic_or_truth_table,
    "Or",
    ([4], [0.0, 0.0, 1.0, 1.0]),
    ([4], [0.0, 1.0, 0.0, 1.0]),
    vec![4],
    [0.0, 1.0, 1.0, 1.0]
);

// a negative zero is false
binary_case!(
    onnx_lower_logic_or_negative_zero_is_false,
    "Or",
    ([3], [-0.0, 1.0, -0.0]),
    ([3], [0.0, 0.0, 1.0]),
    vec![3],
    [0.0, 1.0, 1.0]
);

// [2, 3] against [3]: the row vector broadcasts down both rows
binary_case!(
    onnx_lower_logic_or_broadcasts_a_row,
    "Or",
    ([2, 3], [1.0, 0.0, 1.0, 1.0, 1.0, 0.0]),
    ([3], [1.0, 1.0, 0.0]),
    vec![2, 3],
    [1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
);

// the four 0/1 combinations of two inputs
binary_case!(
    onnx_lower_logic_xor_truth_table,
    "Xor",
    ([4], [0.0, 0.0, 1.0, 1.0]),
    ([4], [0.0, 1.0, 0.0, 1.0]),
    vec![4],
    [0.0, 1.0, 1.0, 0.0]
);

// a negative zero is false
binary_case!(
    onnx_lower_logic_xor_negative_zero_is_false,
    "Xor",
    ([3], [-0.0, 1.0, -0.0]),
    ([3], [0.0, 0.0, 1.0]),
    vec![3],
    [0.0, 1.0, 1.0]
);

// [2, 3] against [3]: the row vector broadcasts down both rows
binary_case!(
    onnx_lower_logic_xor_broadcasts_a_row,
    "Xor",
    ([2, 3], [1.0, 0.0, 1.0, 1.0, 1.0, 0.0]),
    ([3], [1.0, 1.0, 0.0]),
    vec![2, 3],
    [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
);

macro_rules! unary_case {
    ($name:ident, $op:literal, $attribute:expr, $case:expr, $expected:expr) => {
        #[test]
        fn $name() {
            let nodes = vec![node($op, &["x"], $attribute)];
            let (dims, input) = $case;
            let (actual, shape) = evaluate!(nodes, vec![tensor!("x", dims, input)]);

            let expected = $expected;
            let extents: Vec<u64> = dims.iter().map(|extent| *extent as u64).collect();
            assert_nan_positions!($op, actual, expected);
            assert_close!($op, (actual, shape), expected, extents);
        }
    };
}

unary_case!(
    onnx_lower_logic_not_flips_each_value,
    "Not",
    Vec::new(),
    ([4], [0.0, 1.0, 1.0, 0.0]),
    [1.0, 0.0, 0.0, 1.0]
);

// a negative zero is false
unary_case!(
    onnx_lower_logic_not_negative_zero_is_false,
    "Not",
    Vec::new(),
    ([2], [-0.0, 1.0]),
    [1.0, 0.0]
);

unary_case!(
    onnx_lower_logic_not_keeps_the_shape,
    "Not",
    Vec::new(),
    ([2, 2], [1.0, 0.0, 0.0, 1.0]),
    [0.0, 1.0, 1.0, 0.0]
);

// node test test_isnan: [-1.2, nan, inf, 2.8, -inf, inf]
unary_case!(
    onnx_lower_logic_isnan_node_example,
    "IsNaN",
    Vec::new(),
    (
        [6],
        [
            -1.2,
            not_a_number!(),
            infinity!(),
            2.8,
            -infinity!(),
            infinity!()
        ]
    ),
    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
);

// negative zero and both infinities are not NaN
unary_case!(
    onnx_lower_logic_isnan_zero_and_infinities_are_numbers,
    "IsNaN",
    Vec::new(),
    ([4], [-0.0, 0.0, -infinity!(), infinity!()]),
    [0.0, 0.0, 0.0, 0.0]
);

unary_case!(
    onnx_lower_logic_isnan_keeps_the_shape,
    "IsNaN",
    Vec::new(),
    ([2, 2], [not_a_number!(), 1.0, 2.0, not_a_number!()]),
    [1.0, 0.0, 0.0, 1.0]
);

fn int_attribute(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

// node test test_isinf: [-1.2, nan, inf, 2.8, -inf, inf]
macro_rules! isinf_input {
    () => {
        (
            [6],
            [
                -1.2,
                not_a_number!(),
                infinity!(),
                2.8,
                -infinity!(),
                infinity!(),
            ],
        )
    };
}

unary_case!(
    onnx_lower_logic_isinf_node_example,
    "IsInf",
    Vec::new(),
    isinf_input!(),
    [0.0, 0.0, 1.0, 0.0, 1.0, 1.0]
);

// node test test_isinf_negative: detect_positive = 0
unary_case!(
    onnx_lower_logic_isinf_detect_negative_only,
    "IsInf",
    vec![int_attribute("detect_positive", 0)],
    isinf_input!(),
    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
);

// node test test_isinf_positive: detect_negative = 0
unary_case!(
    onnx_lower_logic_isinf_detect_positive_only,
    "IsInf",
    vec![int_attribute("detect_negative", 0)],
    isinf_input!(),
    [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
);

unary_case!(
    onnx_lower_logic_isinf_detecting_neither_is_all_zero,
    "IsInf",
    vec![
        int_attribute("detect_positive", 0),
        int_attribute("detect_negative", 0)
    ],
    isinf_input!(),
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
);

// negative zero and NaN are not infinite
unary_case!(
    onnx_lower_logic_isinf_zero_and_nan_are_finite,
    "IsInf",
    Vec::new(),
    ([2], [-0.0, not_a_number!()]),
    [0.0, 0.0]
);

// node test test_sign: -5..=5
unary_case!(
    onnx_lower_logic_sign_node_example,
    "Sign",
    Vec::new(),
    (
        [11],
        [-5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    ),
    [-1.0, -1.0, -1.0, -1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
);

// NaN maps to NaN, the infinities to their sign, both zeros to zero
unary_case!(
    onnx_lower_logic_sign_nan_infinities_and_zeros,
    "Sign",
    Vec::new(),
    (
        [6],
        [2.5, not_a_number!(), infinity!(), -infinity!(), -0.0, 0.0]
    ),
    [1.0, not_a_number!(), 1.0, -1.0, 0.0, 0.0]
);

unary_case!(
    onnx_lower_logic_sign_keeps_the_shape,
    "Sign",
    Vec::new(),
    ([2, 2], [-3.5, 0.0, 7.0, -0.5]),
    [-1.0, 0.0, 1.0, -1.0]
);
