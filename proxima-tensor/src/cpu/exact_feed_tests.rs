use super::typed_eval::Element;
use super::*;
use crate::op::ConstantLiteral;
use crate::spec::{elementwise, input_leaf, scalar_constant};
use crate::{Extent, Op, ScalarOp};
use proxima_numeric::DType;

const WORD: DType = <ConstantLiteral as Element>::DTYPE;
const WIDE: DType = <u64 as Element>::DTYPE;

// two to the 60 plus one: a u64 no word holds, so a word feed of it would round to two to the 60
const PAST_WORD: u64 = (1 << 60) + 1;

fn wide_program(body: ScalarOp) -> (Vec<Op>, NodeId, NodeId) {
    let mut program = Vec::new();
    let source = input_leaf(&mut program, WIDE, vec![Extent::Static(2)], "x");
    let node = elementwise(&mut program, WIDE, body, &[(source, "s->s")]).expect("node builds");
    let zero = scalar_constant(&mut program, 0.0);
    let reader = elementwise(
        &mut program,
        WORD,
        ScalarOp::Add,
        &[(node, "s->s"), (zero, "->s")],
    )
    .expect("reader builds");
    (program, node, reader)
}

fn exact(values: &[u64]) -> TypedBuffer {
    TypedBuffer::UInt64(values.to_vec())
}

fn held(evaluated: &Evaluated, node: NodeId) -> TypedBuffer {
    evaluated
        .get_typed(node)
        .expect("the node is held in its own row")
        .0
        .clone()
}

#[test]
fn an_exact_input_past_the_word_reaches_an_integer_row_as_it_is() {
    let (program, node, _) = wide_program(ScalarOp::Not);
    let fed = exact(&[PAST_WORD, 1]);

    let evaluated = evaluate_named_exact(&program, &[], &[], (&[("x", &fed)], &[node]))
        .expect("an exact feed runs");

    assert_eq!(held(&evaluated, node), exact(&[!PAST_WORD, !1]));
    assert_ne!(held(&evaluated, node), exact(&[!(PAST_WORD - 1), !1]));
}

#[test]
fn a_word_reader_of_an_exact_input_past_the_word_is_refused_naming_the_node() {
    let (program, node, reader) = wide_program(ScalarOp::Identity);
    let fed = exact(&[PAST_WORD, 1]);

    let refused = evaluate_named_exact(&program, &[], &[], (&[("x", &fed)], &[reader]));

    assert!(
        matches!(refused, Err(TensorError::FormatMismatch { node: named, found, .. }) if named == node && found == WIDE),
        "a word reader must be refused naming the wide node: {refused:?}"
    );
}

#[test]
fn a_word_reader_of_an_exact_input_the_word_holds_reads_its_value() {
    let (program, _, reader) = wide_program(ScalarOp::Identity);
    let fed = exact(&[1000, 7]);

    let evaluated = evaluate_named_exact(&program, &[], &[], (&[("x", &fed)], &[reader]))
        .expect("the reader runs");

    let (read, _) = evaluated.get(reader).expect("the reader is held");
    assert_eq!(read, [1000.0, 7.0]);
    assert_ne!(read, [1001.0, 7.0]);
}

#[test]
fn a_cached_arena_is_unchanged_by_an_exact_feed_before_it() {
    let (program, node, reader) = wide_program(ScalarOp::Identity);
    let fed = exact(&[PAST_WORD, 1]);
    evaluate_named_exact(&program, &[], &[], (&[("x", &fed)], &[node])).expect("exact feed runs");

    let named: [(&str, &[ConstantLiteral]); 1] = [("x", &[5.0, 6.0])];
    let evaluated = evaluate_named(&program, &[], &named, &[reader]).expect("the word feed runs");

    let (read, _) = evaluated.get(reader).expect("the reader is held");
    assert_eq!(read, [5.0, 6.0]);
    assert_ne!(read, [5.0, 7.0]);
}

#[test]
fn an_exact_input_of_another_dtype_than_its_leaf_is_refused_naming_the_leaf() {
    let (program, node, _) = wide_program(ScalarOp::Not);
    let fed = TypedBuffer::UInt32(vec![1, 2]);

    let refused = evaluate_named_exact(&program, &[], &[], (&[("x", &fed)], &[node]));

    assert!(
        matches!(refused, Err(TensorError::FormatMismatch { expected, found, .. }) if expected == WIDE && found == fed.dtype()),
        "{refused:?}"
    );
}

#[test]
fn an_exact_input_no_leaf_carries_is_refused_by_name() {
    let (program, node, _) = wide_program(ScalarOp::Not);
    let fed = exact(&[1, 2]);

    let refused = evaluate_named_exact(&program, &[], &[], (&[("absent", &fed)], &[node]));

    assert!(
        matches!(&refused, Err(TensorError::UnboundInputName(name)) if name == "absent"),
        "{refused:?}"
    );
}

#[test]
fn little_endian_bytes_read_through_their_element_row_exactly() {
    let bytes = PAST_WORD.to_le_bytes();

    let read = TypedBuffer::from_le_bytes(WIDE, &bytes).expect("a whole element reads");

    assert_eq!(read, exact(&[PAST_WORD]));
    assert_ne!(read, exact(&[PAST_WORD - 1]));
    assert_eq!(TypedBuffer::from_le_bytes(WIDE, &bytes[..7]), None);
    assert!(!read.words_are_exact());
    assert!(exact(&[1000]).words_are_exact());
}

#[test]
fn the_first_difference_is_found_past_the_word() {
    let left = exact(&[3, PAST_WORD]);
    let right = exact(&[3, PAST_WORD - 1]);

    let found = left.first_difference(&right).expect("the buffers differ");

    assert_eq!(found.0, 1);
    assert_ne!(found.1, found.2);
    assert_eq!(left.first_difference(&left), None);
}
