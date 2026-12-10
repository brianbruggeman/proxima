use super::compute_element::ComputeElement;
use super::typed_eval::ELEMENT_ROWS;
use super::*;
use crate::op::ConstantLiteral;

/// A sibling of [`float64_island::step`] for a node whose element has an `ELEMENT_ROWS` row
/// and is neither a float nor an integer (a number node may be a gather index, which reads
/// from the word table). The node's word path has already run into `words`; each word is
/// stored into the node's row of `exact`, refused as `NotRepresentable` when the row cannot
/// hold it. Returns whether it stored, so the caller leaves the word slot `None` and a word
/// reader of this node is `FormatMismatch`.
pub(super) fn step(
    computed: &BoundOp,
    element: ComputeElement,
    words: &[ConstantLiteral],
    exact: &mut [Option<TypedBuffer>],
) -> Result<bool, TensorError> {
    let ComputeElement::Exact(row) = element else {
        return Ok(false);
    };
    let row = &ELEMENT_ROWS[usize::from(row)];
    if !holds_exactly_only(row.dtype) {
        return Ok(false);
    }
    let node = computed.node;
    let slot = exact
        .get_mut(node.0 as usize)
        .ok_or(TensorError::SlotMissing { node })?;
    (row.store)(node, words, slot)?;
    Ok(true)
}

fn holds_exactly_only(dtype: DType) -> bool {
    !dtype.is_float() && !dtype.is_integer()
}

/// Whether `dtype` is a node the store runs: the shape `reject_non_float32` admits.
pub(super) fn admits(dtype: DType) -> bool {
    holds_exactly_only(dtype) && ELEMENT_ROWS.iter().any(|row| row.dtype == dtype)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::{Element, evaluate_named};
    use crate::spec::{elementwise, input_leaf};
    use crate::{Extent, Op};
    use proxima_numeric::DType::*;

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
    fn a_word_reader_of_a_bool_node_is_a_format_mismatch() {
        let (mut program, comparison) = comparison_program(ScalarOp::Greater);
        let reader = elementwise(
            &mut program,
            WORD,
            ScalarOp::Add,
            &[(comparison, "s->s"), (comparison, "s->s")],
        )
        .expect("reader builds");

        let named: [(&str, &[ConstantLiteral]); 2] = [("left", &LEFT), ("right", &RIGHT)];
        let refused = evaluate_named(&program, &[], &named, &[comparison, reader]);

        assert!(
            matches!(refused, Err(TensorError::FormatMismatch { node, .. }) if node == comparison),
            "a word reader of a held Bool node must be FormatMismatch: {refused:?}"
        );
    }

    #[test]
    fn only_the_non_number_row_is_stored_and_every_number_row_stays_on_its_word_or_island_path() {
        let stored: Vec<DType> = ELEMENT_ROWS
            .iter()
            .map(|row| row.dtype)
            .filter(|dtype| admits(*dtype))
            .collect();

        assert_eq!(stored, vec![Bool]);
        assert!(!admits(WORD));
    }
}
