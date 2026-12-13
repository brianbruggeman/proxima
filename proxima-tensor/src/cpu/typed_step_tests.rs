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

fn typed_step(
    plan: &mut CpuStepPlan,
    program: &[Op],
    output: NodeId,
    typed: &[(&str, &TypedBuffer)],
) -> Result<Evaluated, TensorError> {
    let mut scratch: BufferPools = (Vec::new(), Vec::new());
    plan.execute_typed(
        (program, 1),
        (&[], &[output]),
        (&[], typed),
        &mut scratch,
        None,
    )
}

#[test]
fn a_typed_input_past_the_word_reaches_an_integer_row_as_it_is_through_the_step() {
    let (program, node, _) = wide_program(ScalarOp::Not);
    let fed = exact(&[PAST_WORD, 1]);

    let evaluated = typed_step(&mut CpuStepPlan::new(), &program, node, &[("x", &fed)])
        .expect("a typed feed runs");

    assert_eq!(held(&evaluated, node), exact(&[!PAST_WORD, !1]));
    assert_ne!(held(&evaluated, node), exact(&[!(PAST_WORD - 1), !1]));
}

#[test]
fn a_word_reader_of_a_typed_input_past_the_word_is_refused_naming_the_node_through_the_step() {
    let (program, node, reader) = wide_program(ScalarOp::Identity);
    let fed = exact(&[PAST_WORD, 1]);

    let refused = typed_step(&mut CpuStepPlan::new(), &program, reader, &[("x", &fed)]);

    assert!(
        matches!(refused, Err(TensorError::FormatMismatch { node: named, found, .. }) if named == node && found == WIDE),
        "a word reader must be refused naming the wide node: {refused:?}"
    );
}

#[test]
fn a_typed_input_of_another_dtype_than_its_leaf_is_refused_naming_the_leaf_through_the_step() {
    let (program, node, _) = wide_program(ScalarOp::Not);
    let fed = TypedBuffer::UInt32(vec![1, 2]);

    let refused = typed_step(&mut CpuStepPlan::new(), &program, node, &[("x", &fed)]);

    assert!(
        matches!(refused, Err(TensorError::FormatMismatch { expected, found, .. }) if expected == WIDE && found == fed.dtype()),
        "{refused:?}"
    );
}

#[test]
fn a_typed_input_no_leaf_carries_is_refused_by_name_through_the_step() {
    let (program, node, _) = wide_program(ScalarOp::Not);
    let fed = exact(&[1, 2]);

    let refused = typed_step(&mut CpuStepPlan::new(), &program, node, &[("absent", &fed)]);

    assert!(
        matches!(&refused, Err(TensorError::UnboundInputName(name)) if name == "absent"),
        "{refused:?}"
    );
}

#[test]
fn a_word_fed_step_after_a_typed_one_reads_its_own_words() {
    let (program, node, reader) = wide_program(ScalarOp::Identity);
    let fed = exact(&[PAST_WORD, 1]);
    let mut plan = CpuStepPlan::new();
    typed_step(&mut plan, &program, node, &[("x", &fed)]).expect("the typed feed runs");
    let named = [("x", QuantizedBlock::from(&[5.0, 6.0][..]))];
    let mut scratch: BufferPools = (Vec::new(), Vec::new());

    let evaluated = plan
        .execute((&program, 1), (&[], &[reader]), &named, &mut scratch, None)
        .expect("the word feed runs");

    let (read, _) = evaluated.get(reader).expect("the reader is held");
    assert_eq!(read, [5.0, 6.0]);
    assert_ne!(read, [5.0, 7.0]);
}
