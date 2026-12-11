use super::typed_eval::{ELEMENT_ROWS, Element};
use super::*;
use crate::op::ConstantLiteral;
use crate::spec::{elementwise, input_leaf, reduce};
use crate::{Extent, Op, ReduceInit, ScalarOp};
use proxima_numeric::DType;

const WORD: DType = <ConstantLiteral as Element>::DTYPE;

// the depth of a fold of eight-bit products whose sum passes the word's exact range
const DEPTH: u32 = 259;
const OPERAND: ConstantLiteral = 255.0;
const SUM: u128 = DEPTH as u128 * 255 * 255;
const _: () = assert!(SUM > 1 << ConstantLiteral::MANTISSA_DIGITS);

fn retagged(program: &mut Vec<Op>, dtype: DType, name: &str) -> NodeId {
    let leaf = input_leaf(program, WORD, vec![Extent::Static(DEPTH)], name);
    elementwise(program, dtype, ScalarOp::Identity, &[(leaf, "s->s")]).expect("retag builds")
}

fn reduce_of_products(dtype: DType) -> (Vec<Op>, NodeId) {
    let mut program = Vec::new();
    let left = retagged(&mut program, dtype, "x");
    let right = retagged(&mut program, dtype, "y");
    let product = elementwise(
        &mut program,
        dtype,
        ScalarOp::Multiply,
        &[(left, "s->s"), (right, "s->s")],
    )
    .expect("product builds");
    let total = reduce(
        &mut program,
        dtype,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        "s->s",
        "->s",
    )
    .expect("reduce builds");
    (program, total)
}

fn stored_sum(dtype: DType) -> TypedBuffer {
    let (program, total) = reduce_of_products(dtype);
    let feed = vec![OPERAND; DEPTH as usize];
    let named: [(&str, &[ConstantLiteral]); 2] = [("x", &feed), ("y", &feed)];
    let evaluated = evaluate_named(&program, &[], &named, &[total]).expect("the fold runs");
    evaluated
        .get_typed(total)
        .expect("the sum is held in its own row")
        .0
        .clone()
}

fn element(dtype: DType, value: u128) -> TypedBuffer {
    let bytes = value.to_le_bytes();
    TypedBuffer::from_le_bytes(dtype, &bytes[..dtype.size_bytes()]).expect("the row holds it")
}

#[test]
fn an_integer_reduce_of_eight_bit_products_is_exact_past_the_word_in_every_wide_row() {
    let mut checked = 0;
    for dtype in ELEMENT_ROWS
        .iter()
        .map(|row| row.dtype)
        .filter(|dtype| dtype.is_integer() && dtype.bits() >= WORD.bits())
    {
        let held = stored_sum(dtype);

        assert_eq!(held, element(dtype, SUM), "{dtype:?}");
        assert_ne!(held, element(dtype, SUM + 1), "{dtype:?}");
        checked += 1;
    }
    assert!(checked > 0);
}

#[test]
fn the_sum_is_past_the_word_so_a_word_fold_would_have_rounded_it() {
    let rounded = SUM as ConstantLiteral;

    assert_ne!(rounded as u128, SUM);
}
