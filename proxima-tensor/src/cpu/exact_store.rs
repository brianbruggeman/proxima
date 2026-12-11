use super::compute_element::ComputeElement;
use super::row_elementwise::RowRun;
use super::typed_eval::{ELEMENT_ROWS, layout_row_check, store_layout_words};
use super::*;
use crate::op::ConstantLiteral;

/// Whether `computed` runs through its integer row's own program ([`run_in_row`]) instead of the
/// word path then [`step`]'s store: an elementwise node, or a reduce that accumulates in the row's
/// own element, over plain operands whose body steps are all closed over the row's integers
/// ([`row_defines`]), so each step is the row's own exact arithmetic and a value past the word's
/// exact range is stored as is. A reduce folds in the row, so a sum past the word's significand
/// is the integer sum, never a rounded word. A body with a step the row does not define (divide,
/// floor, the transcendentals, a negation of an unsigned row) keeps the word path and its
/// exactness checks.
pub(super) fn runs_in_row(computed: &BoundOp, element: ComputeElement) -> bool {
    let ComputeElement::Exact(row) = element else {
        return false;
    };
    let dtype = ELEMENT_ROWS[usize::from(row)].dtype;
    let plain = computed
        .operands()
        .iter()
        .all(|(_, _, gather, packed)| gather.is_none() && packed.is_none());
    dtype.is_integer() && plain && row_closes_body(computed, dtype)
}

// the body steps of the node, and for a reduce its fold op, are all steps the row defines
fn row_closes_body(computed: &BoundOp, dtype: DType) -> bool {
    match &computed.kind {
        BoundOpKind::Elementwise { body, .. } => {
            body.steps.iter().all(|step| row_defines(dtype, step.op))
        }
        BoundOpKind::Reduce {
            keep: Keep::Reduce,
            accumulator,
            reduce_op,
            out_scatter: None,
            epilogue_body,
            epilogue_operands,
            ..
        } => {
            *accumulator == dtype
                && row_defines(dtype, *reduce_op)
                && reduce_epilogue_is_identity(epilogue_body, epilogue_operands)
                && computed
                    .element_body()
                    .steps
                    .iter()
                    .all(|step| row_defines(dtype, step.op))
        }
        _ => false,
    }
}

/// Whether integer row `dtype` computes `op` on its own values with the result the word path
/// would reach: a difference or negation leaves an unsigned row's range, so only a signed row
/// takes it.
fn row_defines(dtype: DType, body: ScalarOp) -> bool {
    match body {
        ScalarOp::Subtract | ScalarOp::Negate => dtype.is_signed_integer(),
        ScalarOp::Identity
        | ScalarOp::Add
        | ScalarOp::Multiply
        | ScalarOp::Maximum
        | ScalarOp::Minimum
        | ScalarOp::Greater
        | ScalarOp::Equal
        | ScalarOp::Select
        | ScalarOp::And
        | ScalarOp::Or
        | ScalarOp::Xor
        | ScalarOp::Not
        | ScalarOp::ShiftLeft
        | ScalarOp::ShiftRight => true,
        _ => false,
    }
}

/// The refusal for a node whose body holds a bitwise step the row did not run: a word is a float,
/// so the word path never emulates it, and the node is named with its own dtype.
pub(super) fn refuse_bitwise_words(computed: &BoundOp) -> Result<(), TensorError> {
    let BoundOpKind::Elementwise { body, .. } = &computed.kind else {
        return Ok(());
    };
    match body.steps.iter().find(|step| step.op.requires_integer()) {
        Some(step) => Err(TensorError::UnsupportedScalarOp {
            node: computed.node,
            op: step.op,
            dtype: computed.dtype,
        }),
        None => Ok(()),
    }
}

/// Runs a [`runs_in_row`] node into its row's slot of `exact`, reading an operand from `exact`
/// when it holds the row's own element and from its word otherwise. `Held` leaves each value's
/// exact word in `narrowed`; `PastWord` clears the node's word slot, so a word reader is refused
/// by [`slot_words`] naming the node; `Declined` stored nothing, because an operand word is not
/// an integer the row holds, and the word path runs with its own refusal.
pub(super) fn run_in_row<B: Deref<Target = [ConstantLiteral]>>(
    computed: &BoundOp,
    element: ComputeElement,
    buffers: &mut [Option<B>],
    exact: &mut [Option<TypedBuffer>],
    (typed_pool, narrowed): (&mut Vec<TypedBuffer>, &mut Vec<ConstantLiteral>),
) -> Result<RowRun, TensorError> {
    let ComputeElement::Exact(row) = element else {
        return Ok(RowRun::Declined);
    };
    let views: Vec<_> = computed
        .operands()
        .iter()
        .map(|(source, ..)| {
            let words = buffers.get(source.0 as usize).and_then(Option::as_deref);
            (*source, words)
        })
        .collect();
    let ran = (ELEMENT_ROWS[usize::from(row)].own)(computed, &views, exact, typed_pool, narrowed)?;
    drop(views);
    if matches!(ran, RowRun::PastWord) {
        buffers
            .get_mut(computed.node.0 as usize)
            .and_then(Option::take);
    }
    Ok(ran)
}

/// A sibling of [`float64_island::step`] for a node whose element has an `ELEMENT_ROWS` row
/// other than the wide float. The node's word path has already run into `words`; each word is
/// converted into the node's row of `exact` (a float row rounds through the format codec, an
/// integer or Bool row refuses a word it cannot hold as `NotRepresentable`), and `words` is
/// rewritten with the row's own values, so a word reader and an output read agree. An empty slot
/// is first seeded from `typed_pool` with a buffer of the row's dtype, so the evaluator that
/// returns every exact buffer to the pool at the end of a call draws them again on the next.
pub(super) fn step(
    computed: &BoundOp,
    element: ComputeElement,
    words: &mut [ConstantLiteral],
    (exact, typed_pool): (&mut [Option<TypedBuffer>], &mut Vec<TypedBuffer>),
) -> Result<(), TensorError> {
    if element == ComputeElement::Word || element.is_wide() {
        return Ok(());
    }
    let node = computed.node;
    let slot = exact
        .get_mut(node.0 as usize)
        .ok_or(TensorError::SlotMissing { node })?;
    match element {
        ComputeElement::Exact(row) => {
            let store = &ELEMENT_ROWS[usize::from(row)];
            seed_from_pool(slot, store.dtype, typed_pool);
            (store.store)(node, words, slot)
        }
        ComputeElement::Layout(dtype) => store_layout_words(node, dtype, words, slot),
        ComputeElement::Word => Ok(()),
    }
}

fn seed_from_pool(slot: &mut Option<TypedBuffer>, dtype: DType, typed_pool: &mut Vec<TypedBuffer>) {
    if slot.is_some() {
        return;
    }
    if let Some(index) = typed_pool.iter().position(|held| held.dtype() == dtype) {
        *slot = Some(typed_pool.swap_remove(index));
    }
}

/// Whether `dtype` is a node the store runs: the shape `reject_non_float32` admits.
pub(super) fn admits(dtype: DType) -> bool {
    let element = ComputeElement::of(dtype);
    element != ComputeElement::Word && !element.is_wide()
}

/// The refusal for a node whose dtype no row holds and the codec cannot narrow to, naming the
/// node and dtype with proxima-numeric's own error; `None` when the store admits the dtype.
pub(super) fn refusal(node: NodeId, dtype: DType) -> Option<TensorError> {
    if ComputeElement::of(dtype) != ComputeElement::Word {
        return None;
    }
    layout_row_check(dtype)
        .err()
        .map(|cause| TensorError::LayoutRefused { node, dtype, cause })
}

/// Whether `expr` is a node the store runs: an elementwise, reduce (scan, scatter, contraction),
/// constant or iota whose element has a row the store converts into.
pub(super) fn admits_node(expr: &Op) -> bool {
    matches!(
        expr,
        Op::Elementwise { .. } | Op::Reduce(_) | Op::Constant { .. } | Op::Iota { .. }
    ) && admits(expr.dtype())
}

/// Whether `expr` is an input leaf of an element the store has a row for: fed as words it is read
/// through the word table, fed as an exact buffer ([`evaluate_named_exact`](super::evaluate_named_exact))
/// it is read from the exact table, so an integer row reads the leaf at its own width. Only a
/// leaf every elementwise reader of which runs in that same row is admitted: a leaf of that
/// element read by a reader of another element (a packed weight bound as words) stays refused.
pub(super) fn admits_input(program: &[Op], node: NodeId) -> bool {
    let Some(expr) = program.get(node.0 as usize) else {
        return false;
    };
    let reads_in_row = |consumer: &Op| match consumer {
        Op::Elementwise { operands, body, .. } => {
            let reads = operands.iter().any(|(operand, _)| *operand == node);
            !reads || consumer.dtype() == expr.dtype() || *body == ScalarOp::BitCast
        }
        Op::Reduce(fold) => fold.operand != node,
        _ => true,
    };
    let reads_as_bits = |consumer: &Op| match consumer {
        Op::Elementwise { operands, body, .. } => {
            operands.iter().all(|(operand, _)| *operand != node) || *body == ScalarOp::BitCast
        }
        other => !other_reads(other, node),
    };
    let held = admits(expr.dtype())
        || (ComputeElement::of(expr.dtype()).is_wide() && program.iter().all(reads_as_bits));
    matches!(expr, Op::Input { .. }) && held && program.iter().all(reads_in_row)
}

// whether a non-elementwise node reads `node` as its fold operand
fn other_reads(consumer: &Op, node: NodeId) -> bool {
    matches!(consumer, Op::Reduce(fold) if fold.operand == node)
}

/// Whether `expr` is a node [`float64_island::step`] runs in the wide row: an elementwise, reduce,
/// constant or iota whose element is the widest float. Both rejection passes call this, so an
/// island node is one rule for inputs and for requested outputs.
pub(super) fn is_wide_island_node(expr: &Op) -> bool {
    matches!(
        expr,
        Op::Elementwise { .. } | Op::Reduce(_) | Op::Constant { .. } | Op::Iota { .. }
    ) && ComputeElement::of(expr.dtype()).is_wide()
}

/// Hands each requested output the wide table still holds back into `exact`, the carrier this
/// store's outputs already use, so an evaluator's `finish` reads one table for every non-f32
/// output. An output is never retired, so its wide buffer is still live here.
pub(super) fn hand_back<E: Element>(
    wide: &[Option<Cow<'static, [E]>>],
    outputs: &[NodeId],
    exact: &mut [Option<TypedBuffer>],
) {
    for node in outputs {
        let held = wide.get(node.0 as usize).and_then(Option::as_deref);
        if let (Some(values), Some(slot)) = (held, exact.get_mut(node.0 as usize)) {
            *slot = Some(E::wrap(values.to_vec()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::{Element, evaluate_named};
    use crate::map::{self, AxisTerm, IndexMap};
    use crate::op::ReduceInit;
    use crate::op::append;
    use crate::spec::{elementwise, input_leaf, reduce, scalar_constant};
    use crate::{Extent, Op};
    use proxima_numeric::DType::*;
    use proxima_numeric::{
        FloatLayout, NumericError, NumericFormat, Overflow, Rounding, narrow_to_format,
    };

    const WORD: DType = <ConstantLiteral as Element>::DTYPE;

    fn comparison_program(body: ScalarOp) -> (Vec<Op>, NodeId) {
        let mut program = Vec::new();
        let shape = || vec![Extent::Static(4)];
        let left = input_leaf(&mut program, WORD, shape(), "left");
        let right = input_leaf(&mut program, WORD, shape(), "right");
        let operands = [(left, "s->s"), (right, "s->s")];
        let node = elementwise(&mut program, Bool, body, &operands).expect("comparison builds");
        (program, node)
    }

    const LEFT: [ConstantLiteral; 4] = [3.0, 1.5, -2.0, 7.0];
    const RIGHT: [ConstantLiteral; 4] = [2.0, 1.5, 4.0, -7.0];

    fn evaluate(program: &[Op], node: NodeId) -> Result<crate::cpu::Evaluated, TensorError> {
        let named: [(&str, &[ConstantLiteral]); 2] = [("left", &LEFT), ("right", &RIGHT)];
        evaluate_named(program, &[], &named, &[node])
    }

    #[test]
    fn a_greater_over_float_operands_is_stored_as_bool_exactly() {
        let (program, node) = comparison_program(ScalarOp::Greater);

        let evaluated = evaluate(&program, node).expect("a comparison with a bool output runs");

        let (stored, _) = evaluated.get_typed(node).expect("the output is held");
        assert_eq!(stored, &TypedBuffer::Bool(vec![true, false, false, true]));
        assert_ne!(stored, &TypedBuffer::Bool(vec![true, true, false, true]));
    }

    #[test]
    fn a_word_that_is_not_zero_or_one_is_not_representable_naming_the_node() {
        let mut program = Vec::new();
        let source = input_leaf(&mut program, WORD, vec![Extent::Static(4)], "left");
        let node = elementwise(&mut program, Bool, ScalarOp::Identity, &[(source, "s->s")])
            .expect("retag builds");
        let named: [(&str, &[ConstantLiteral]); 1] = [("left", &[0.0, 1.0, 0.5, 1.0])];

        let refused = evaluate_named(&program, &[], &named, &[node]);

        assert!(
            matches!(refused, Err(TensorError::NotRepresentable { node: named, dtype }) if named == node && dtype == Bool),
            "0.5 stored as Bool must be refused naming the node: {refused:?}"
        );
    }

    #[test]
    fn a_word_reader_of_a_bool_node_reads_the_stored_zero_and_one() {
        let (mut program, comparison) = comparison_program(ScalarOp::Greater);
        let reader = elementwise(
            &mut program,
            WORD,
            ScalarOp::Add,
            &[(comparison, "s->s"), (comparison, "s->s")],
        )
        .expect("reader builds");

        let named: [(&str, &[ConstantLiteral]); 2] = [("left", &LEFT), ("right", &RIGHT)];
        let evaluated = evaluate_named(&program, &[], &named, &[reader]).expect("reader runs");

        let (read, _) = evaluated.get(reader).expect("the reader is held");
        assert_eq!(read, [2.0, 0.0, 0.0, 2.0]);
        assert_ne!(read, [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn every_row_but_the_word_and_the_wide_float_is_stored() {
        let stored = ELEMENT_ROWS.iter().filter(|row| admits(row.dtype)).count();

        assert_eq!(stored, ELEMENT_ROWS.len() - 2);
        assert!(!admits(WORD));
        assert!(admits(Bool));
    }

    fn retag(dtype: DType) -> (Vec<Op>, NodeId, NodeId) {
        let mut program = Vec::new();
        let source = input_leaf(&mut program, WORD, vec![Extent::Static(1)], "x");
        let node = elementwise(&mut program, dtype, ScalarOp::Identity, &[(source, "s->s")])
            .expect("retag builds");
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

    #[test]
    fn a_value_stored_to_a_row_below_the_word_is_read_back_rounded_by_a_word_consumer() {
        let rows = ELEMENT_ROWS
            .iter()
            .map(|row| row.dtype)
            .filter(|dtype| dtype.is_float() && dtype.bits() < WORD.bits());
        let mut checked = 0;
        for dtype in rows {
            let (program, _, reader) = retag(dtype);
            let named: [(&str, &[ConstantLiteral]); 1] = [("x", &[0.1])];

            let evaluated = evaluate_named(&program, &[], &named, &[reader]).expect("runs");

            let (read, _) = evaluated.get(reader).expect("the reader is held");
            let rounded = narrow_to_format(
                0.1,
                &dtype.numeric_format(),
                Rounding::NearestTiesEven,
                Overflow::Format,
            )
            .expect("the row narrows");
            assert_eq!(read, [rounded], "{dtype:?}");
            assert_ne!(read, [0.1], "{dtype:?}");
            checked += 1;
        }
        assert!(checked > 0);
    }

    #[test]
    fn a_fraction_stored_to_an_integer_row_is_not_representable_naming_the_node() {
        let mut checked = 0;
        for dtype in ELEMENT_ROWS
            .iter()
            .map(|row| row.dtype)
            .filter(|dtype| dtype.is_integer())
        {
            let (program, node, reader) = retag(dtype);
            let named: [(&str, &[ConstantLiteral]); 1] = [("x", &[2.5])];

            let refused = evaluate_named(&program, &[], &named, &[reader]);

            assert!(
                matches!(refused, Err(TensorError::NotRepresentable { node: named, .. }) if named == node),
                "2.5 stored to {dtype:?} must be refused naming the node: {refused:?}"
            );
            checked += 1;
        }
        assert!(checked > 0);
    }

    fn read_as_word(program: &mut Vec<Op>, node: NodeId, node_map: &str, zero_map: &str) -> NodeId {
        let zero = scalar_constant(program, 0.0);
        elementwise(
            program,
            WORD,
            ScalarOp::Add,
            &[(node, node_map), (zero, zero_map)],
        )
        .expect("reader builds")
    }

    fn run_reader(
        program: &[Op],
        reader: NodeId,
        feed: &[ConstantLiteral],
    ) -> Vec<ConstantLiteral> {
        let named: [(&str, &[ConstantLiteral]); 1] = [("x", feed)];
        let evaluated = evaluate_named(program, &[], &named, &[reader]).expect("runs");
        evaluated
            .get(reader)
            .expect("the reader is held")
            .0
            .to_vec()
    }

    #[test]
    fn an_integer_reduce_node_runs_and_stores_its_sum_exactly() {
        let mut checked = 0;
        for dtype in ELEMENT_ROWS
            .iter()
            .map(|row| row.dtype)
            .filter(|dtype| dtype.is_integer() && dtype.bits() >= WORD.bits())
        {
            let mut program = Vec::new();
            let source = input_leaf(&mut program, WORD, vec![Extent::Static(4)], "x");
            let held = elementwise(&mut program, dtype, ScalarOp::Identity, &[(source, "s->s")])
                .expect("retag builds");
            let total = reduce(
                &mut program,
                dtype,
                ScalarOp::Add,
                ReduceInit::Zero,
                held,
                "s->s",
                "->s",
            )
            .expect("reduce builds");
            let reader = read_as_word(&mut program, total, "->", "->");

            let read = run_reader(&program, reader, &[1.0, 2.0, 3.0, 4.0]);

            assert_eq!(read, [10.0], "{dtype:?}");
            assert_ne!(read, [11.0], "{dtype:?}");
            checked += 1;
        }
        assert!(checked > 0);
    }

    #[test]
    fn an_integer_iota_node_runs_and_stores_its_positions() {
        let mut checked = 0;
        for dtype in ELEMENT_ROWS
            .iter()
            .map(|row| row.dtype)
            .filter(|dtype| dtype.is_integer())
        {
            let mut program = Vec::new();
            let positions = crate::op::append(
                &mut program,
                Op::Iota {
                    dtype,
                    extent: Extent::Static(3),
                },
            );
            let reader = read_as_word(&mut program, positions, "s->s", "->s");

            let read = run_reader(&program, reader, &[]);

            assert_eq!(read, [0.0, 1.0, 2.0], "{dtype:?}");
            assert_ne!(read, [0.0, 1.0, 3.0], "{dtype:?}");
            checked += 1;
        }
        assert!(checked > 0);
    }

    fn sum_stored_to(
        dtype: DType,
        left: ConstantLiteral,
    ) -> (Result<TypedBuffer, TensorError>, NodeId) {
        let mut program = Vec::new();
        let first = input_leaf(&mut program, WORD, vec![Extent::Static(1)], "x");
        let second = input_leaf(&mut program, WORD, vec![Extent::Static(1)], "y");
        let node = elementwise(
            &mut program,
            dtype,
            ScalarOp::Add,
            &[(first, "s->s"), (second, "s->s")],
        )
        .expect("sum builds");
        let named: [(&str, &[ConstantLiteral]); 2] = [("x", &[left]), ("y", &[2.0])];
        let outcome = evaluate_named(&program, &[], &named, &[node]).and_then(|evaluated| {
            evaluated
                .get_typed(node)
                .map(|(held, _)| held.clone())
                .ok_or(TensorError::SlotMissing { node })
        });
        (outcome, node)
    }

    #[test]
    fn an_integer_sum_past_the_word_exact_range_is_stored_exactly_in_its_own_row() {
        let mut checked = 0;
        for dtype in ELEMENT_ROWS
            .iter()
            .map(|row| row.dtype)
            .filter(|dtype| dtype.is_integer() && dtype.bits() >= WORD.bits())
        {
            let (at_limit, _) = sum_stored_to(dtype, 16_777_214.0);
            let (past_limit, _) = sum_stored_to(dtype, 16_777_215.0);

            let (at_limit, past_limit) = (
                at_limit.expect("2^24 stores"),
                past_limit.expect("2^24 + 1 stores"),
            );
            assert_ne!(
                past_limit, at_limit,
                "{dtype:?}: 2^24 + 1 must not round to 2^24"
            );
            checked += 1;
        }
        assert!(checked > 0);
    }

    #[test]
    fn an_integer_sum_inside_the_word_exact_range_is_stored() {
        let mut checked = 0;
        for dtype in ELEMENT_ROWS
            .iter()
            .map(|row| row.dtype)
            .filter(|dtype| dtype.is_integer() && dtype.bits() >= WORD.bits())
        {
            let (stored, _) = sum_stored_to(dtype, 16_777_000.0);

            assert!(stored.is_ok(), "{dtype:?}: {stored:?}");
            checked += 1;
        }
        assert!(checked > 0);
    }

    #[test]
    fn an_integer_node_still_gathers_rows_by_its_stored_value() {
        let mut checked = 0;
        for dtype in ELEMENT_ROWS
            .iter()
            .map(|row| row.dtype)
            .filter(|dtype| dtype.is_integer())
        {
            let mut program = Vec::new();
            let extents = vec![Extent::Static(4), Extent::Static(2)];
            let table = input_leaf(&mut program, WORD, extents, "table");
            let source = input_leaf(&mut program, WORD, vec![Extent::Static(3)], "ids");
            let ids = elementwise(&mut program, dtype, ScalarOp::Identity, &[(source, "s->s")])
                .expect("ids build");
            let gathered_map = IndexMap::Computed {
                indices: ids,
                index_map: map::projection(2, &[0]),
                base: map::IndexPattern {
                    iter_rank: 2,
                    axes: vec![
                        map::AxisIndex::default(),
                        map::AxisIndex {
                            terms: core::iter::once(AxisTerm::projection(1)).collect(),
                            offset: 0,
                            len: None,
                        },
                    ],
                },
                gathered_dim: 0,
            };
            let operands = vec![(table, gathered_map)];
            let body = ScalarOp::Identity;
            let gathered = append(
                &mut program,
                Op::Elementwise {
                    dtype: WORD,
                    body,
                    operands,
                    name: None,
                },
            );
            let rows: [ConstantLiteral; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
            let named: [(&str, &[ConstantLiteral]); 2] =
                [("table", &rows), ("ids", &[3.0, 0.0, 2.0])];

            let evaluated = evaluate_named(&program, &[], &named, &[gathered]).expect("gathers");

            let (read, _) = evaluated.get(gathered).expect("the gather is held");
            assert_eq!(read, [6.0, 7.0, 0.0, 1.0, 4.0, 5.0], "{dtype:?}");
            assert_ne!(read, [0.0, 1.0, 0.0, 1.0, 0.0, 1.0], "{dtype:?}");
            checked += 1;
        }
        assert!(checked > 0);
    }

    fn named_dtype(name: &str) -> DType {
        NumericFormat::from_name(name)
            .and_then(|format| format.to_dtype())
            .expect("the config spelling names a dtype")
    }

    fn layout_of(dtype: DType) -> FloatLayout {
        let NumericFormat::Scalar(layout) = dtype.numeric_format() else {
            panic!("{dtype:?} is not a scalar layout");
        };
        layout
    }

    fn layout_words_stored(dtype: DType, feed: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
        let (program, node) = layout_program(dtype, feed.len());
        let named: [(&str, &[ConstantLiteral]); 1] = [("x", feed)];
        let evaluated =
            evaluate_named(&program, &[], &named, &[node]).expect("the layout row stores");
        let (stored, _) = evaluated.get_typed(node).expect("the output is held");
        assert_eq!(stored.dtype(), dtype);
        stored.to_words().expect("the layout row reads as words")
    }

    fn layout_program(dtype: DType, count: usize) -> (Vec<Op>, NodeId) {
        let mut program = Vec::new();
        let extent = vec![Extent::Static(count as u32)];
        let source = input_leaf(&mut program, WORD, extent, "x");
        let node = elementwise(&mut program, dtype, ScalarOp::Identity, &[(source, "s->s")])
            .expect("retag builds");
        (program, node)
    }

    const BASE: [ConstantLiteral; 4] = [1.0; 4];

    fn step_feed() -> [ConstantLiteral; 4] {
        let step: ConstantLiteral = 2.0;
        [step.powi(-40); 4]
    }

    fn wide_difference_program(wide: DType, reduced: bool) -> (Vec<Op>, NodeId) {
        let mut program = Vec::new();
        let shape = || vec![Extent::Static(4)];
        let base = input_leaf(&mut program, WORD, shape(), "base");
        let step = input_leaf(&mut program, WORD, shape(), "step");
        let widen = |program: &mut Vec<Op>, node| {
            elementwise(program, wide, ScalarOp::Identity, &[(node, "s->s")])
                .expect("a widening convert builds")
        };
        let wide_base = widen(&mut program, base);
        let wide_step = widen(&mut program, step);
        let operands = [(wide_base, "s->s"), (wide_step, "s->s")];
        let sum =
            elementwise(&mut program, wide, ScalarOp::Add, &operands).expect("a wide add builds");
        let operands = [(sum, "s->s"), (wide_base, "s->s")];
        let difference = elementwise(&mut program, wide, ScalarOp::Subtract, &operands)
            .expect("a wide subtract builds");
        if !reduced {
            return (program, difference);
        }
        let total = append(
            &mut program,
            Op::Reduce(crate::op::Reduce {
                dtype: wide,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: difference,
                in_map: IndexMap::Affine(map::projection(1, &[0])),
                out_map: IndexMap::Affine(map::projection(1, &[])),
                keep: crate::op::Keep::Reduce,
                name: None,
            }),
        );
        (program, total)
    }

    fn wide_words(program: &[Op], node: NodeId, wide: DType) -> Vec<ConstantLiteral> {
        let feed = step_feed();
        let named: [(&str, &[ConstantLiteral]); 2] = [("base", &BASE), ("step", &feed)];
        let evaluated =
            evaluate_named(program, &[], &named, &[node]).expect("a wide island output");
        let (stored, _) = evaluated.get_typed(node).expect("the output is held");
        assert_eq!(stored.dtype(), wide);
        stored.to_words().expect("the wide row reads as words")
    }

    #[test]
    fn a_wide_elementwise_output_keeps_the_bits_a_narrow_pass_loses() {
        let fixture = crate::test_support::widened_sum_of_squares(1, 1);
        let wide = fixture.program[fixture.widened.0 as usize].dtype();
        let (program, node) = wide_difference_program(wide, false);

        let words = wide_words(&program, node, wide);

        assert_eq!(words, vec![step_feed()[0]; 4]);
        assert_ne!(words, vec![0.0; 4], "control: a narrow pass reads zero");
    }

    #[test]
    fn a_wide_reduce_output_keeps_the_bits_a_narrow_pass_loses() {
        let fixture = crate::test_support::widened_sum_of_squares(1, 1);
        let wide = fixture.program[fixture.widened.0 as usize].dtype();
        let (program, node) = wide_difference_program(wide, true);

        let words = wide_words(&program, node, wide);

        assert_eq!(words, vec![4.0 * step_feed()[0]]);
        assert_ne!(words, vec![0.0], "control: a narrow pass reads zero");
    }

    fn wide_square_minus_one_program(wide: DType) -> (Vec<Op>, NodeId) {
        let mut program = Vec::new();
        let shape = || vec![Extent::Static(4)];
        let base = input_leaf(&mut program, WORD, shape(), "base");
        let one = input_leaf(&mut program, WORD, shape(), "one");
        let squared = elementwise(
            &mut program,
            wide,
            ScalarOp::Multiply,
            &[(base, "s->s"), (base, "s->s")],
        )
        .expect("a wide multiply of two graph inputs builds");
        let operands = [(squared, "s->s"), (one, "s->s")];
        let node = elementwise(&mut program, wide, ScalarOp::Subtract, &operands)
            .expect("a wide subtract builds");
        (program, node)
    }

    #[test]
    fn a_graph_input_read_by_a_wide_node_is_widened_before_the_arithmetic() {
        let fixture = crate::test_support::widened_sum_of_squares(1, 1);
        let wide = fixture.program[fixture.widened.0 as usize].dtype();
        let (program, node) = wide_square_minus_one_program(wide);
        let two: ConstantLiteral = 2.0;
        let base = 1.0 + two.powi(-12);
        let named: [(&str, &[ConstantLiteral]); 2] = [("base", &[base; 4]), ("one", &[1.0; 4])];

        let evaluated = evaluate_named(&program, &[], &named, &[node]).expect("wide inputs run");

        let (stored, _) = evaluated.get_typed(node).expect("the output is held");
        let words = stored.to_words().expect("the wide row reads as words");
        assert_eq!(words, vec![two.powi(-11) + two.powi(-24); 4]);
        assert_ne!(
            words,
            vec![two.powi(-11); 4],
            "control: a narrow multiply loses the low bit"
        );
    }

    #[test]
    fn a_wide_maximum_of_two_graph_inputs_picks_the_larger_per_element() {
        let fixture = crate::test_support::widened_sum_of_squares(1, 1);
        let wide = fixture.program[fixture.widened.0 as usize].dtype();
        let mut program = Vec::new();
        let shape = || vec![Extent::Static(4)];
        let left = input_leaf(&mut program, WORD, shape(), "left");
        let right = input_leaf(&mut program, WORD, shape(), "right");
        let operands = [(left, "s->s"), (right, "s->s")];
        let node = elementwise(&mut program, wide, ScalarOp::Maximum, &operands)
            .expect("a wide maximum builds");

        let evaluated = evaluate(&program, node).expect("a wide maximum of inputs runs");

        let (stored, _) = evaluated.get_typed(node).expect("the output is held");
        let words = stored.to_words().expect("the wide row reads as words");
        assert_eq!(words, vec![3.0, 1.5, 4.0, 7.0]);
        assert_ne!(
            words,
            LEFT.to_vec(),
            "control: the right operand wins at index 2"
        );
    }

    #[test]
    fn a_wide_output_that_is_not_an_island_node_is_refused_naming_the_node() {
        let fixture = crate::test_support::widened_sum_of_squares(1, 1);
        let wide = fixture.program[fixture.widened.0 as usize].dtype();
        let mut program = Vec::new();
        let node = input_leaf(&mut program, wide, vec![Extent::Static(4)], "base");
        let named: [(&str, &[ConstantLiteral]); 1] = [("base", &BASE)];

        let refused = evaluate_named(&program, &[], &named, &[node]);

        assert!(
            matches!(refused, Err(TensorError::NotLowerable { node: named, .. }) if named == node),
            "a wide input is no island node and must be refused by name: {refused:?}"
        );
        let (island, island_node) = wide_difference_program(wide, false);
        assert!(is_wide_island_node(&island[island_node.0 as usize]));
        assert!(!is_wide_island_node(&program[node.0 as usize]));
    }

    #[test]
    fn every_float8_and_float4_layout_stores_its_max_normal_and_rounds_a_tie_to_even() {
        let names = [
            "float8_e4m3fn",
            "float8_e4m3fnuz",
            "float8_e5m2",
            "float8_e5m2fnuz",
            "e2m1",
        ];
        let half: ConstantLiteral = 0.5;
        for name in names {
            let dtype = named_dtype(name);
            let layout = layout_of(dtype);
            let max_normal = layout.max_normal();
            let step = half.powi(i32::from(layout.mantissa_bits));

            let max_stored = layout_words_stored(dtype, &[max_normal]);
            let ties = layout_words_stored(dtype, &[1.0 + step / 2.0, 1.0 + step * 1.5]);

            assert_eq!(max_stored, [max_normal], "{name}");
            assert_ne!(max_stored, [max_normal / 2.0], "{name}");
            assert_eq!(ties, [1.0, 1.0 + step * 2.0], "{name}");
            assert_ne!(ties, [1.0 + step, 1.0 + step], "{name}");
        }
    }

    #[test]
    fn an_int4_value_is_stored_at_both_ends_of_its_range() {
        for (name, low, high) in [("int4", -8.0, 7.0), ("uint4", 0.0, 15.0)] {
            let stored = layout_words_stored(named_dtype(name), &[low, high]);

            assert_eq!(stored, [low, high], "{name}");
            assert_ne!(stored, [low + 1.0, high], "{name}");
        }
    }

    #[test]
    fn an_int4_value_past_its_range_is_refused_naming_the_node() {
        for (name, past) in [
            ("int4", 8.0),
            ("int4", -9.0),
            ("uint4", 16.0),
            ("uint4", -1.0),
        ] {
            let dtype = named_dtype(name);
            let (program, node) = layout_program(dtype, 1);
            let named: [(&str, &[ConstantLiteral]); 1] = [("x", &[past])];

            let refused = evaluate_named(&program, &[], &named, &[node]);

            assert!(
                matches!(refused, Err(TensorError::NotRepresentable { node: named, .. }) if named == node),
                "{past} stored to {name} must be refused naming the node: {refused:?}"
            );
        }
    }

    #[test]
    fn a_layout_the_codec_cannot_narrow_to_is_refused_naming_the_dtype_and_the_codec_error() {
        let supported = named_dtype("float8_e4m3fn");
        let wide = DType::Layout(FloatLayout {
            mantissa_bits: 40,
            ..layout_of(supported)
        });
        let (program, node) = layout_program(wide, 1);
        let named: [(&str, &[ConstantLiteral]); 1] = [("x", &[1.0])];

        let refused = evaluate_named(&program, &[], &named, &[node]);

        let Err(TensorError::LayoutRefused {
            node: refused_node,
            dtype,
            cause,
        }) = refused
        else {
            panic!("a 44-bit layout must be refused by name: {refused:?}");
        };
        assert_eq!((refused_node, dtype), (node, wide));
        assert!(
            matches!(cause, NumericError::WidthUnsupported { .. }),
            "{cause:?}"
        );
        assert!(!admits(wide));
        assert!(admits(supported), "control: a supported layout is admitted");
    }

    fn mapped_wide_read(
        extent: &[u32],
        pattern: map::IndexPattern,
        feed: &[ConstantLiteral],
    ) -> Vec<ConstantLiteral> {
        let fixture = crate::test_support::widened_sum_of_squares(1, 1);
        let wide = fixture.program[fixture.widened.0 as usize].dtype();
        let mut program = Vec::new();
        let shape = extent.iter().map(|&len| Extent::Static(len)).collect();
        let source = input_leaf(&mut program, WORD, shape, "x");
        let node = append(
            &mut program,
            Op::Elementwise {
                dtype: wide,
                body: ScalarOp::Identity,
                operands: vec![(source, IndexMap::Affine(pattern))],
                name: None,
            },
        );
        let named: [(&str, &[ConstantLiteral]); 1] = [("x", feed)];
        let evaluated = evaluate_named(&program, &[], &named, &[node])
            .expect("a widening convert reads its operand through the operand's map");
        let (stored, _) = evaluated.get_typed(node).expect("the output is held");
        stored.to_words().expect("the wide row reads as words")
    }

    fn windowed_pattern(coeff: i32, offset: i32, len: u32) -> map::IndexPattern {
        map::IndexPattern {
            iter_rank: 1,
            axes: vec![map::AxisIndex {
                terms: core::iter::once(AxisTerm::scaled(0, coeff)).collect(),
                offset,
                len: Some(Extent::Static(len)),
            }],
        }
    }

    #[test]
    fn a_widening_convert_reads_a_reversed_scan_back_in_reverse_order() {
        let scanned = [1.0, 2.0, 3.0, 4.0, 5.0];

        let words = mapped_wide_read(&[5], windowed_pattern(-1, 4, 5), &scanned);

        assert_eq!(words, [5.0, 4.0, 3.0, 2.0, 1.0]);
        assert_ne!(words, scanned, "control: an unmapped read keeps the order");
    }

    #[test]
    fn a_widening_convert_reads_an_axis_zero_scan_through_its_transpose() {
        let scanned = [1.0, 2.0, 3.0, 5.0, 7.0, 9.0];

        let words = mapped_wide_read(&[2, 3], map::projection(2, &[1, 0]), &scanned);

        assert_eq!(words, [1.0, 5.0, 2.0, 7.0, 3.0, 9.0]);
        assert_ne!(words, scanned, "control: an unmapped read keeps the order");
    }

    fn mapped_narrow_read(
        pattern: map::IndexPattern,
        feed: &[ConstantLiteral],
    ) -> Vec<ConstantLiteral> {
        let fixture = crate::test_support::widened_sum_of_squares(1, 1);
        let wide = fixture.program[fixture.widened.0 as usize].dtype();
        let mut program = Vec::new();
        let extent = u32::try_from(feed.len()).expect("a small feed");
        let source = input_leaf(&mut program, WORD, vec![Extent::Static(extent)], "x");
        let widened = append(
            &mut program,
            Op::Elementwise {
                dtype: wide,
                body: ScalarOp::Identity,
                operands: vec![(source, IndexMap::Affine(windowed_pattern(1, 0, extent)))],
                name: None,
            },
        );
        let node = append(
            &mut program,
            Op::Elementwise {
                dtype: WORD,
                body: ScalarOp::Identity,
                operands: vec![(widened, IndexMap::Affine(pattern))],
                name: None,
            },
        );
        let named: [(&str, &[ConstantLiteral]); 1] = [("x", feed)];
        let evaluated = evaluate_named(&program, &[], &named, &[node])
            .expect("a narrowing node reads the wide table through its map");
        evaluated.get(node).expect("the output is held").0.to_vec()
    }

    #[test]
    fn a_narrowing_node_reads_a_wide_node_through_a_reversed_map() {
        let held = [1.0, 2.0, 3.0, 4.0, 5.0];

        let words = mapped_narrow_read(windowed_pattern(-1, 4, 5), &held);

        assert_eq!(words, [5.0, 4.0, 3.0, 2.0, 1.0]);
        assert_ne!(words, held, "control: an unmapped read keeps the order");
    }

    fn summed_with_a_wide_operand(feed: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
        let fixture = crate::test_support::widened_sum_of_squares(1, 1);
        let wide = fixture.program[fixture.widened.0 as usize].dtype();
        let mut program = Vec::new();
        let extent = u32::try_from(feed.len()).expect("a small feed");
        let source = input_leaf(&mut program, WORD, vec![Extent::Static(extent)], "x");
        let same = || IndexMap::Affine(windowed_pattern(1, 0, extent));
        let widened = append(
            &mut program,
            Op::Elementwise {
                dtype: wide,
                body: ScalarOp::Identity,
                operands: vec![(source, same())],
                name: None,
            },
        );
        let node = append(
            &mut program,
            Op::Elementwise {
                dtype: WORD,
                body: ScalarOp::Add,
                operands: vec![(source, same()), (widened, same())],
                name: None,
            },
        );
        let named: [(&str, &[ConstantLiteral]); 1] = [("x", feed)];
        let evaluated = evaluate_named(&program, &[], &named, &[node])
            .expect("a word node reads a wide operand narrowed beside a word operand");
        evaluated.get(node).expect("the output is held").0.to_vec()
    }

    #[test]
    fn a_word_node_with_two_operands_reads_its_wide_operand_narrowed() {
        let held = [1.0, 2.0, 3.0];

        let words = summed_with_a_wide_operand(&held);

        assert_eq!(words, [2.0, 4.0, 6.0]);
        assert_ne!(words, held, "control: the sum is not the lone operand");
    }

    #[test]
    fn a_widening_convert_reads_an_exclusive_scan_as_the_window_of_its_padded_extent() {
        let padded = [0.0, 1.0, 3.0, 6.0, 10.0, 15.0];

        let words = mapped_wide_read(&[6], windowed_pattern(1, 0, 5), &padded);

        assert_eq!(words, [0.0, 1.0, 3.0, 6.0, 10.0]);
        assert_ne!(
            words,
            [1.0, 3.0, 6.0, 10.0, 15.0],
            "control: the window starts at the padded zero"
        );
    }
}
