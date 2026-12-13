//! A wide-element `DFT` lowered through wide codes: the lowered leaves hold the exact words of
//! `Lowered::initializer_bytes` (the little-endian bytes of the bound dtype), never the lossy
//! `initializers` copy. The element type comes from the ONNX tensor, so no layout is spelled here.
//!
//! The words are correctly rounded constants. `hsqt2` is the constant of pocketfft's `pass8`
//! (pocketfft_hdronly.h:1180-1262), the wide value nearest sqrt(1/2). `cos` and `sin` of pi/8 are
//! the values nearest 0.92387953251128675613 and 0.38268343236508977173, the twiddles
//! `comp_twiddle` (pocketfft_hdronly.h:1564) reads for a length-16 plan whose first pass has
//! `ido = 4`.
//!
//! The cpu evaluators cannot run these programs yet: the untyped one is f32-only and the typed one
//! refuses the f32 `Iota` and `Constant` nodes that `concat_pair` emits, so the output words of a
//! wide DFT are not asserted here.

// the harness asserts on a successful lowering, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};

const HSQT2: u64 = 0x3FE6_A09E_667F_3BCD;
const COS_EIGHTH: u64 = 0x3FED_906B_CF32_8D46;
const SIN_EIGHTH: u64 = 0x3FD8_7DE2_A6AE_A963;
const ONE: u64 = 0x3FF0_0000_0000_0000;

fn flag(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn impulse(length: usize, last: usize) -> TensorProto<'static> {
    let mut values = vec![0.0; length * last];
    values[last] = 1.0;
    TensorProto {
        dims: vec![1, length as i64, last as i64],
        data_type: 11,
        double_data: values,
        name: "x",
        ..TensorProto::default()
    }
}

fn graph(
    signal: TensorProto<'static>,
    attribute: Vec<AttributeProto<'static>>,
) -> GraphProto<'static> {
    let node = NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "DFT",
        name: "dft",
        attribute,
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        name: "dft_graph",
        initializer: vec![signal],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn leaf_words(graph: &GraphProto<'_>, suffix: &str) -> Result<Vec<Vec<u64>>, LowerError> {
    let lowered = lower_graph(graph)?;
    let input_dtype = lowered.initializer_bytes[0].1;
    let found = lowered
        .initializer_bytes
        .iter()
        .filter(|(name, _, _)| name.ends_with(suffix))
        .inspect(|(_, dtype, _)| {
            assert_eq!(*dtype, input_dtype, "a table leaf has the signal's dtype")
        })
        .map(|(_, _, bytes)| {
            let (words, _) = bytes.as_chunks::<8>();
            words.iter().map(|word| u64::from_le_bytes(*word)).collect()
        })
        .collect();
    Ok(found)
}

#[test]
fn the_octal_pass_binds_hsqt2_as_one_exact_leaf() {
    let found = leaf_words(&graph(impulse(8, 2), vec![flag("axis", 1)]), "/Scalar")
        .expect("the wide length-8 DFT lowers");

    assert_eq!(found, vec![vec![HSQT2]]);
}

#[test]
fn altered_control_hsqt2_one_ulp_off_is_not_the_leaf() {
    let found = leaf_words(&graph(impulse(8, 2), vec![flag("axis", 1)]), "/Scalar")
        .expect("the wide length-8 DFT lowers");

    assert_ne!(found, vec![vec![HSQT2 ^ 1]]);
}

#[test]
fn the_length_sixteen_twiddle_row_holds_the_correctly_rounded_roots() {
    let attribute = vec![flag("axis", 1)];
    let real = leaf_words(&graph(impulse(16, 2), attribute.clone()), "/TwRe0").expect("lowers");
    let imag = leaf_words(&graph(impulse(16, 2), attribute), "/TwIm0").expect("lowers");

    assert_eq!(real[0][..4], [ONE, COS_EIGHTH, HSQT2, SIN_EIGHTH]);
    assert_eq!(imag[0][..4], [0, SIN_EIGHTH, HSQT2, COS_EIGHTH]);
}

#[test]
fn altered_control_the_sine_of_an_eighth_is_not_its_cosine() {
    let attribute = vec![flag("axis", 1)];
    let imag = leaf_words(&graph(impulse(16, 2), attribute), "/TwIm0").expect("lowers");

    assert_ne!(imag[0][1], COS_EIGHTH);
}

#[test]
fn a_real_onesided_forward_is_refused_by_name_where_its_constants_are_literals() {
    let attribute = vec![flag("axis", 1), flag("onesided", 1)];
    let refused = lower_graph(&graph(impulse(3, 1), attribute));
    let message = format!("{}", refused.expect_err("the pass constants are literals"));

    assert!(message.contains("PROXIMAONNX-195"), "{message}");
    assert!(message.contains("DFT of"), "{message}");
}
