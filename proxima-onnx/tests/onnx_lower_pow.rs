//! `Pow` with a runtime exponent lowered through
//! [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU backend. The
//! node-suite expectations are decoded from the ONNX v1.22.0 backend node
//! tests (`protoc --decode_raw` plus a `unpack("f<*")` of `raw_data`); each
//! C99 Annex F.9.4.4 row is a hand-written case named for its row, with the
//! reference being numpy.power as `onnx/reference/ops/op_pow.py` calls it.
//! Every value check has a control that alters the expected value and must
//! fail; zero expectations also compare the sign bit.

use std::error::Error;

use proxima_onnx::Lowered;
use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{
    Dimension, DimensionValue, GraphProto, NodeProto, TensorProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{Op, ScalarOp};

type Outcome = Result<(), Box<dyn Error>>;
type Output = (Vec<ConstantLiteral>, Vec<u64>);
type Feed<'data> = (&'static str, &'data [ConstantLiteral], &'data [i64]);

const TOLERANCE: ConstantLiteral = 1e-4;
const ALTERATION: ConstantLiteral = 1e-2;
const NAN: ConstantLiteral = ConstantLiteral::NAN;
const INF: ConstantLiteral = ConstantLiteral::INFINITY;
const NEG_INF: ConstantLiteral = ConstantLiteral::NEG_INFINITY;

fn tensor_type(dims: &[i64]) -> TypeProto<'static> {
    let dim = dims
        .iter()
        .map(|&extent| Dimension {
            value: Some(DimensionValue::Value(extent)),
            ..Dimension::default()
        })
        .collect();
    let tensor = TypeProtoTensor {
        elem_type: 1,
        shape: Some(TensorShapeProto { dim }),
    };
    TypeProto {
        value: Some(TypeValue::Tensor(tensor)),
        ..TypeProto::default()
    }
}

fn graph_input(name: &'static str, dims: &[i64]) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name,
        r#type: Some(tensor_type(dims)),
        ..ValueInfoProto::default()
    }
}

fn pow_node() -> NodeProto<'static> {
    NodeProto {
        input: vec!["x", "y"],
        output: vec!["z"],
        op_type: "Pow",
        name: "pow_node",
        ..NodeProto::default()
    }
}

fn pow_graph(feeds: &[Feed<'_>], initializer: Vec<TensorProto<'static>>) -> GraphProto<'static> {
    GraphProto {
        node: vec![pow_node()],
        name: "pow_graph",
        input: feeds
            .iter()
            .map(|&(name, _, dims)| graph_input(name, dims))
            .collect(),
        initializer,
        output: vec![ValueInfoProto {
            name: "z",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn lower_pow(
    feeds: &[Feed<'_>],
    initializer: Vec<TensorProto<'static>>,
) -> Result<Lowered, Box<dyn Error>> {
    Ok(lower_graph(&pow_graph(feeds, initializer))?)
}

fn evaluate(lowered: &Lowered, feeds: &[Feed<'_>]) -> Result<Output, Box<dyn Error>> {
    let mut named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    named.extend(feeds.iter().map(|&(name, data, _)| (name, data)));
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
        .map_err(|error| format!("{error:?}"))?;
    let (data, _) = evaluated.get(output).ok_or("graph output missing")?;
    Ok((data.to_vec(), lowered.graph_output_shapes[0].1.clone()))
}

fn run_pow(
    feeds: &[Feed<'_>],
    initializer: Vec<TensorProto<'static>>,
) -> Result<Output, Box<dyn Error>> {
    evaluate(&lower_pow(feeds, initializer)?, feeds)
}

fn same(actual: ConstantLiteral, expected: ConstantLiteral) -> bool {
    if expected.is_nan() {
        return actual.is_nan();
    }
    if expected.is_infinite() || expected == 0.0 {
        return actual == expected && actual.is_sign_negative() == expected.is_sign_negative();
    }
    (actual - expected).abs() <= TOLERANCE * expected.abs()
}

fn all_same(actual: &[ConstantLiteral], expected: &[ConstantLiteral]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(left, right)| same(*left, *right))
}

fn altered(expected: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
    let mut copy = expected.to_vec();
    let first = copy[0];
    copy[0] = if first.is_finite() && first != 0.0 {
        first * (1.0 + ALTERATION)
    } else {
        1.0
    };
    copy
}

fn sign_flipped(expected: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
    expected
        .iter()
        .map(|&value| if value == 0.0 { -value } else { value })
        .collect()
}

fn check(label: &str, actual: &Output, expected: &[ConstantLiteral], shape: &[u64]) -> Outcome {
    if !all_same(&actual.0, expected) {
        return Err(format!("{label}: {:?} != {expected:?}", actual.0).into());
    }
    if all_same(&actual.0, &altered(expected)) {
        return Err(format!("{label}: the altered control must fail").into());
    }
    if expected.contains(&0.0) && all_same(&actual.0, &sign_flipped(expected)) {
        return Err(format!("{label}: the sign-flipped zero control must fail").into());
    }
    if actual.1 != shape {
        return Err(format!("{label}: logical shape {:?} != {shape:?}", actual.1).into());
    }
    Ok(())
}

fn annex_row(
    label: &str,
    base: &[ConstantLiteral],
    exponent: &[ConstantLiteral],
    expected: &[ConstantLiteral],
) -> Outcome {
    let dims = [base.len() as i64];
    let out = run_pow(&[("x", base, &dims), ("y", exponent, &dims)], Vec::new())?;
    check(label, &out, expected, &[base.len() as u64])
}

fn node_suite(
    label: &str,
    feeds: [Feed<'_>; 2],
    expected: &[ConstantLiteral],
    shape: &[u64],
) -> Outcome {
    let out = run_pow(&feeds, Vec::new())?;
    check(label, &out, expected, shape)
}

const POW_BASE: [ConstantLiteral; 60] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
    17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0,
    33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0, 48.0,
    49.0, 50.0, 51.0, 52.0, 53.0, 54.0, 55.0, 56.0, 57.0, 58.0, 59.0,
];
const POW_EXPONENT: [ConstantLiteral; 60] = [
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
    2.269_754_6,
    -1.454_365_7,
    0.045_758_516,
    -0.187_183_86,
    1.532_779_2,
    1.469_358_8,
    0.154_947_43,
    0.378_162_53,
    -0.887_785_73,
    -1.980_796_5,
    -0.347_912_16,
    0.156_348_97,
    1.230_290_7,
    1.202_379_8,
    -0.387_326_8,
    -0.302_302_75,
    -1.048_553,
    -1.420_018,
    -1.706_270_2,
    1.950_775_4,
    -0.509_652_2,
    -0.438_074_3,
    -1.252_795_3,
    0.777_490_4,
    -1.613_897_8,
    -0.212_740_29,
    -0.895_466_57,
    0.386_902_5,
    -0.510_805_13,
    -1.180_632_2,
    -0.028_182_229,
    0.428_331_88,
    0.066_517_22,
    0.302_471_9,
    -0.634_322_1,
    -0.362_741_17,
];
const POW_EXPECTED: [ConstantLiteral; 60] = [
    0.0,
    1.0,
    1.970_740_8,
    11.726_752,
    13.316_251,
    0.207_449_35,
    5.486_716_3,
    0.744_883_4,
    0.806_833_8,
    2.464_964,
    1.393_296_6,
    32.694_126,
    6.626_704_7,
    1.366_278,
    3.226_443_8,
    2.468_490_6,
    62.957_94,
    0.559_194_9,
    2.471_640_3,
    0.080_876_43,
    0.000_476_962,
    7.315_215,
    14.469_008,
    0.097_582_79,
    1357.5033,
    0.009_265_822,
    1.160_772_4,
    0.539_599_84,
    165.262_28,
    140.8599,
    1.693_854_7,
    3.664_182_7,
    0.046_105_14,
    0.000_982_048_6,
    0.293_210_72,
    1.743_465_9,
    82.168_32,
    76.837_654,
    0.244_403_53,
    0.330_382_32,
    0.020_900_43,
    0.005_126_464_6,
    0.001_699_409_7,
    1536.4911,
    0.145_348_56,
    0.188_699_22,
    0.008_258_568,
    19.954_46,
    0.001_934_855_1,
    0.436_945_44,
    0.030_104_343,
    4.577_867,
    0.132_879_11,
    0.009_210_099_5,
    0.893_670_2,
    5.564_841_7,
    1.307_027_1,
    3.397_056_8,
    0.076_105_95,
    0.227_844_77,
];
const BCAST_ARRAY_BASE: [ConstantLiteral; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
const BCAST_ARRAY_EXPONENT: [ConstantLiteral; 3] = [1.0, 2.0, 3.0];
const BCAST_ARRAY_EXPECTED: [ConstantLiteral; 6] = [1.0, 4.0, 27.0, 4.0, 25.0, 216.0];
const BCAST_SCALAR_BASE: [ConstantLiteral; 3] = [1.0, 2.0, 3.0];
const BCAST_SCALAR_EXPONENT: [ConstantLiteral; 1] = [2.0];
const BCAST_SCALAR_EXPECTED: [ConstantLiteral; 3] = [1.0, 4.0, 9.0];
const EXAMPLE_BASE: [ConstantLiteral; 3] = [1.0, 2.0, 3.0];
const EXAMPLE_EXPONENT: [ConstantLiteral; 3] = [4.0, 5.0, 6.0];
const EXAMPLE_EXPECTED: [ConstantLiteral; 3] = [1.0, 32.0, 729.0];

// node test test_pow: 3x4x5 base 0..59 against a random exponent
#[test]
fn onnx_lower_pow_node_test_pow() -> Outcome {
    let feeds = [
        ("x", &POW_BASE[..], &[3, 4, 5][..]),
        ("y", &POW_EXPONENT[..], &[3, 4, 5][..]),
    ];
    node_suite("test_pow", feeds, &POW_EXPECTED, &[3, 4, 5])
}

// node test test_pow_bcast_array: a [2, 3] base against a [3] exponent
#[test]
fn onnx_lower_pow_node_test_pow_bcast_array() -> Outcome {
    let feeds = [
        ("x", &BCAST_ARRAY_BASE[..], &[2, 3][..]),
        ("y", &BCAST_ARRAY_EXPONENT[..], &[3][..]),
    ];
    node_suite(
        "test_pow_bcast_array",
        feeds,
        &BCAST_ARRAY_EXPECTED,
        &[2, 3],
    )
}

// node test test_pow_bcast_scalar: a [3] base against a rank-0 exponent that is a graph input
#[test]
fn onnx_lower_pow_node_test_pow_bcast_scalar() -> Outcome {
    let feeds = [
        ("x", &BCAST_SCALAR_BASE[..], &[3][..]),
        ("y", &BCAST_SCALAR_EXPONENT[..], &[][..]),
    ];
    node_suite("test_pow_bcast_scalar", feeds, &BCAST_SCALAR_EXPECTED, &[3])
}

// node test test_pow_example: 1, 2, 3 against 4, 5, 6
#[test]
fn onnx_lower_pow_node_test_pow_example() -> Outcome {
    let feeds = [
        ("x", &EXAMPLE_BASE[..], &[3][..]),
        ("y", &EXAMPLE_EXPONENT[..], &[3][..]),
    ];
    node_suite("test_pow_example", feeds, &EXAMPLE_EXPECTED, &[3])
}

// F.9.4.4: pow(x, +-0) = 1 for every x, including NaN, +-0 and +-inf
#[test]
fn onnx_lower_pow_zero_exponent_is_one_for_every_base() -> Outcome {
    let base = [NAN, INF, NEG_INF, 0.0, -0.0, 2.0, -2.0];
    let exponent = [0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0];
    annex_row("zero exponent", &base, &exponent, &[1.0; 7])
}

// F.9.4.4: pow(+1, y) = 1 for every y, including NaN and +-inf
#[test]
fn onnx_lower_pow_unit_base_is_one_for_every_exponent() -> Outcome {
    let base = [1.0; 6];
    let exponent = [NAN, INF, NEG_INF, 2.0, -3.0, 0.5];
    annex_row("unit base", &base, &exponent, &[1.0; 6])
}

// F.9.4.4: pow(+-0, y) for y a negative odd integer is +-inf
#[test]
fn onnx_lower_pow_zero_base_negative_odd_exponent_keeps_the_sign() -> Outcome {
    annex_row(
        "zero base, negative odd",
        &[0.0, -0.0],
        &[-3.0, -3.0],
        &[INF, NEG_INF],
    )
}

// F.9.4.4: pow(+-0, y) for y negative and not an odd integer is +inf
#[test]
fn onnx_lower_pow_zero_base_negative_even_or_fractional_exponent_is_infinite() -> Outcome {
    let base = [0.0, -0.0, 0.0, -0.0];
    let exponent = [-2.0, -2.0, -2.5, -2.5];
    annex_row("zero base, negative even", &base, &exponent, &[INF; 4])
}

// F.9.4.4: pow(+-0, y) for y a positive odd integer is +-0
#[test]
fn onnx_lower_pow_zero_base_positive_odd_exponent_keeps_the_sign() -> Outcome {
    annex_row(
        "zero base, positive odd",
        &[0.0, -0.0],
        &[3.0, 3.0],
        &[0.0, -0.0],
    )
}

// F.9.4.4: pow(+-0, y) for y positive and not an odd integer is +0
#[test]
fn onnx_lower_pow_zero_base_positive_even_or_fractional_exponent_is_zero() -> Outcome {
    let base = [0.0, -0.0, 0.0, -0.0];
    let exponent = [2.0, 2.0, 2.5, 2.5];
    annex_row("zero base, positive even", &base, &exponent, &[0.0; 4])
}

// F.9.4.4: pow(-1, +-inf) = 1
#[test]
fn onnx_lower_pow_minus_one_base_infinite_exponent_is_one() -> Outcome {
    annex_row(
        "minus one base",
        &[-1.0, -1.0],
        &[INF, NEG_INF],
        &[1.0, 1.0],
    )
}

// F.9.4.4: pow(x, -inf) = +inf and pow(x, +inf) = +0 for |x| < 1
#[test]
fn onnx_lower_pow_small_magnitude_base_infinite_exponent() -> Outcome {
    let base = [0.5, -0.5, 0.5, -0.5];
    let exponent = [INF, INF, NEG_INF, NEG_INF];
    annex_row(
        "small magnitude base",
        &base,
        &exponent,
        &[0.0, 0.0, INF, INF],
    )
}

// F.9.4.4: pow(x, -inf) = +0 and pow(x, +inf) = +inf for |x| > 1
#[test]
fn onnx_lower_pow_large_magnitude_base_infinite_exponent() -> Outcome {
    let base = [2.0, -2.0, 2.0, -2.0];
    let exponent = [INF, INF, NEG_INF, NEG_INF];
    annex_row(
        "large magnitude base",
        &base,
        &exponent,
        &[INF, INF, 0.0, 0.0],
    )
}

// F.9.4.4: pow(-inf, y) is -0, +0, +0 for y negative odd, even, fractional and -inf, +inf, +inf for y positive odd, even, fractional
#[test]
fn onnx_lower_pow_negative_infinite_base() -> Outcome {
    let exponent = [-3.0, -2.0, -2.5, 3.0, 2.0, 2.5];
    let expected = [-0.0, 0.0, 0.0, NEG_INF, INF, INF];
    annex_row(
        "negative infinite base",
        &[NEG_INF; 6],
        &exponent,
        &expected,
    )
}

// F.9.4.4: pow(+inf, y) = +0 for y < 0 and +inf for y > 0
#[test]
fn onnx_lower_pow_positive_infinite_base() -> Outcome {
    let exponent = [-3.0, -0.5, 2.0, 0.5];
    annex_row(
        "positive infinite base",
        &[INF; 4],
        &exponent,
        &[0.0, 0.0, INF, INF],
    )
}

// F.9.4.4: a NaN operand gives NaN unless pow(x, 0) or pow(1, y) applies
#[test]
fn onnx_lower_pow_nan_operand_propagates() -> Outcome {
    let base = [NAN, 2.0, NAN, -2.0];
    let exponent = [2.0, NAN, NAN, NAN];
    annex_row("nan operand", &base, &exponent, &[NAN; 4])
}

// numpy.power: a negative base with an integer exponent takes its sign from the exponent's parity
#[test]
fn onnx_lower_pow_negative_base_integer_exponent_follows_parity() -> Outcome {
    let base = [-2.0, -2.0, -2.0, -3.0];
    let exponent = [3.0, 2.0, -3.0, 2.0];
    annex_row("negative base", &base, &exponent, &[-8.0, 4.0, -0.125, 9.0])
}

// F.9.4.4: pow(finite x < 0, finite non-integer y) is NaN
#[test]
fn onnx_lower_pow_negative_base_fractional_exponent_is_nan() -> Outcome {
    let base = [-2.0, -8.0, -0.5];
    let exponent = [0.5, 0.333_333_34, 1.5];
    annex_row("negative base, fractional", &base, &exponent, &[NAN; 3])
}

// a [2, 1] base and a [1, 3] exponent both widen to [2, 3]
#[test]
fn onnx_lower_pow_broadcast_widens_base_and_exponent() -> Outcome {
    let feeds = [
        ("x", &[2.0, 3.0][..], &[2, 1][..]),
        ("y", &[1.0, 2.0, 3.0][..], &[1, 3][..]),
    ];
    let out = run_pow(&feeds, Vec::new())?;
    check("broadcast", &out, &[2.0, 4.0, 8.0, 3.0, 9.0, 27.0], &[2, 3])
}

fn has_logarithm(lowered: &Lowered) -> bool {
    lowered.program.iter().any(|op| {
        matches!(
            op,
            Op::Elementwise {
                body: ScalarOp::Logarithm,
                ..
            }
        )
    })
}

fn scalar_exponent(value: ConstantLiteral) -> TensorProto<'static> {
    TensorProto {
        dims: Vec::new(),
        data_type: 1,
        float_data: vec![value],
        name: "y",
        ..TensorProto::default()
    }
}

// a lower-time-constant exponent still lowers to repeated Multiply, so no Logarithm; a graph-input exponent needs one
#[test]
fn onnx_lower_pow_constant_exponent_keeps_the_existing_path() -> Outcome {
    let base = ("x", &[1.0, 2.0, 3.0][..], &[3][..]);
    let constant = lower_pow(&[base], vec![scalar_exponent(2.0)])?;
    let runtime = lower_pow(&[base, ("y", &[2.0][..], &[][..])], Vec::new())?;
    let out = evaluate(&constant, &[base])?;

    check("constant exponent", &out, &[1.0, 4.0, 9.0], &[3])?;
    assert!(
        !has_logarithm(&constant),
        "a constant exponent must not lower a Logarithm"
    );
    assert!(
        has_logarithm(&runtime),
        "the control: a runtime exponent lowers a Logarithm"
    );
    Ok(())
}

fn has_input_leaf(lowered: &Lowered, leaf: &str) -> bool {
    lowered
        .program
        .iter()
        .any(|op| matches!(op, Op::Input { name: Some(found), .. } if found == leaf))
}

#[test]
fn onnx_lower_pow_initializer_exponent_binds_no_input_leaf() -> Outcome {
    let base = ("x", &[1.0, 2.0, 3.0][..], &[3][..]);
    let runtime_feed = ("y", &[3.0][..], &[][..]);
    let folded = lower_pow(&[base], vec![scalar_exponent(3.0)])?;
    let runtime = lower_pow(&[base, runtime_feed], Vec::new())?;

    check(
        "initializer exponent",
        &evaluate(&folded, &[base])?,
        &[1.0, 8.0, 27.0],
        &[3],
    )?;
    check(
        "input exponent",
        &evaluate(&runtime, &[base, runtime_feed])?,
        &[1.0, 8.0, 27.0],
        &[3],
    )?;
    assert!(has_input_leaf(&folded, "x"), "the base stays a live leaf");
    assert!(
        !has_input_leaf(&folded, "y"),
        "an initializer exponent that folds must not leave a dead input leaf"
    );
    assert!(
        has_input_leaf(&runtime, "y"),
        "the control: a graph-input exponent is a live leaf"
    );
    Ok(())
}
