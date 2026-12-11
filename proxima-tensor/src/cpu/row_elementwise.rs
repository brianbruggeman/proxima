use super::typed_eval::{Element, TypedBuffer, exact_integer_word, run_elementwise_typed};
use super::*;
use crate::op::ConstantLiteral;

/// What [`run_row_elementwise`] did with one node.
pub(super) enum RowRun {
    /// An operand word is not an integer the row holds; nothing was stored and the word path runs.
    Declined,
    /// The row's slot holds the node's values and `narrowed` holds each as its exact word.
    Held,
    /// The row's slot holds the node's values; one is past the word's exact range, so `narrowed`
    /// is unused and a word reader of the node is refused.
    PastWord,
}

/// Each operand source of a node with its word buffer, when the word table holds one.
pub(super) type WordOperands<'a> = [(NodeId, Option<&'a [ConstantLiteral]>)];

/// Runs an elementwise node through `T`'s own program and stores the result in its exact slot,
/// the integer counterpart of the f64 island's wide run: the body is [`run_elementwise_typed`],
/// so every value is a `T`, never a word that rounded. An operand reads from the exact table
/// when it holds a `T` there, from its word otherwise; a word the row cannot hold exactly
/// declines the run. A node with neither table holding an operand is refused naming the operand.
pub(super) fn run_row_elementwise<T: Element>(
    computed: &BoundOp,
    operands: &WordOperands<'_>,
    exact: &mut [Option<TypedBuffer>],
    typed_pool: &mut Vec<TypedBuffer>,
    narrowed: &mut Vec<ConstantLiteral>,
) -> Result<RowRun, TensorError> {
    let node = computed.node;
    let slot = exact
        .get_mut(node.0 as usize)
        .ok_or(TensorError::SlotMissing { node })?;
    let mut output = own_output::<T>(computed.output_len(), slot, typed_pool);
    let Some(table) = operand_table::<T>(node, operands, exact)? else {
        typed_pool.push(T::wrap(output));
        return Ok(RowRun::Declined);
    };
    run_elementwise_typed::<T>(computed, &table, &[], &mut output)?;
    drop(table);
    let fits = exact_words::<T>(node, &output, narrowed);
    let slot = exact
        .get_mut(node.0 as usize)
        .ok_or(TensorError::SlotMissing { node })?;
    *slot = Some(T::wrap(output));
    Ok(match fits {
        true => RowRun::Held,
        false => RowRun::PastWord,
    })
}

fn own_output<T: Element>(
    length: usize,
    slot: &mut Option<TypedBuffer>,
    typed_pool: &mut Vec<TypedBuffer>,
) -> Vec<T> {
    match slot.take().map(T::unwrap_owned) {
        Some(Ok(mut data)) => {
            data.clear();
            data.resize(length, T::default());
            data
        }
        Some(Err(other)) => {
            typed_pool.push(other);
            take_or_allocate_element::<T>(typed_pool, length)
        }
        None => take_or_allocate_element::<T>(typed_pool, length),
    }
}

type OperandTable<'held, T> = Vec<Option<Cow<'held, [T]>>>;

fn operand_table<'held, T: Element>(
    node: NodeId,
    operands: &WordOperands<'held>,
    exact: &'held [Option<TypedBuffer>],
) -> Result<Option<OperandTable<'held, T>>, TensorError> {
    let size = operands
        .iter()
        .map(|(source, _)| source.0 as usize + 1)
        .max()
        .unwrap_or(0);
    let mut table: Vec<Option<Cow<'held, [T]>>> = (0..size).map(|_| None).collect();
    for (source, words) in operands {
        let index = source.0 as usize;
        if table[index].is_some() {
            continue;
        }
        let held = exact.get(index).and_then(Option::as_ref);
        match read_operand::<T>(node, (*source, *words), held)? {
            Some(values) => table[index] = Some(values),
            None => return Ok(None),
        }
    }
    Ok(Some(table))
}

fn read_operand<'held, T: Element>(
    node: NodeId,
    (source, words): (NodeId, Option<&[ConstantLiteral]>),
    held: Option<&'held TypedBuffer>,
) -> Result<Option<Cow<'held, [T]>>, TensorError> {
    match (held.and_then(T::unwrap_block), words) {
        (Some(data), _) => Ok(Some(Cow::Borrowed(data))),
        (None, Some(words)) => Ok(widen_words::<T>(node, words).map(Cow::Owned)),
        (None, None) => Err(unreadable_operand::<T>(source, held)),
    }
}

fn widen_words<T: Element>(node: NodeId, words: &[ConstantLiteral]) -> Option<Vec<T>> {
    words
        .iter()
        .map(|&word| T::from_word(node, word).ok())
        .collect()
}

fn unreadable_operand<T: Element>(source: NodeId, held: Option<&TypedBuffer>) -> TensorError {
    match held {
        Some(other) => TensorError::FormatMismatch {
            node: source,
            expected: T::DTYPE,
            found: other.dtype(),
        },
        None => TensorError::SlotMissing { node: source },
    }
}

fn exact_words<T: Element>(
    node: NodeId,
    values: &[T],
    narrowed: &mut Vec<ConstantLiteral>,
) -> bool {
    narrowed.clear();
    for &value in values {
        match exact_integer_word::<T>(node, value.to_word()) {
            Ok(word) => narrowed.push(word),
            Err(_) => return false,
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::evaluate_named;
    use crate::spec::{elementwise, input_leaf, scalar_constant};
    use crate::{Extent, Op, ScalarOp};
    use proxima_numeric::DType;

    const WORD: DType = <ConstantLiteral as Element>::DTYPE;

    // a word the node suite's full-range Int32 bitwise outputs reach: above 2^24, exact as a word
    const PAST_WORD: ConstantLiteral = 1_073_741_952.0;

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

    fn stored(dtype: DType, word: ConstantLiteral) -> TypedBuffer {
        let (program, node, _) = retag(dtype);
        let named: [(&str, &[ConstantLiteral]); 1] = [("x", &[word])];
        let evaluated =
            evaluate_named(&program, &[], &named, &[node]).expect("an integer retag runs");
        evaluated
            .get_typed(node)
            .expect("the output is held")
            .0
            .clone()
    }

    #[test]
    fn an_int32_retag_of_a_word_past_two_to_the_24_is_stored_as_that_integer() {
        let held = stored(<i32 as Element>::DTYPE, PAST_WORD);

        assert_eq!(held, TypedBuffer::Int32(vec![1_073_741_952]));
        assert_ne!(held, TypedBuffer::Int32(vec![1_073_741_953]));
    }

    #[test]
    fn a_uint64_retag_of_a_word_past_two_to_the_53_is_stored_as_that_integer() {
        let held = stored(<u64 as Element>::DTYPE, 1_152_921_504_606_846_976.0);

        assert_eq!(held, TypedBuffer::UInt64(vec![1 << 60]));
        assert_ne!(held, TypedBuffer::UInt64(vec![(1 << 60) + 1]));
    }

    #[test]
    fn a_negative_int32_retag_past_the_word_exact_range_keeps_its_sign() {
        let held = stored(<i32 as Element>::DTYPE, -PAST_WORD);

        assert_eq!(held, TypedBuffer::Int32(vec![-1_073_741_952]));
        assert_ne!(held, TypedBuffer::Int32(vec![1_073_741_952]));
    }

    #[test]
    fn a_word_reader_of_an_int32_node_past_the_word_exact_range_is_refused_naming_the_node() {
        let (program, node, reader) = retag(<i32 as Element>::DTYPE);
        let named: [(&str, &[ConstantLiteral]); 1] = [("x", &[PAST_WORD])];

        let refused = evaluate_named(&program, &[], &named, &[reader]);

        assert!(
            matches!(refused, Err(TensorError::FormatMismatch { node: named, found, .. }) if named == node && found == <i32 as Element>::DTYPE),
            "a word reader must be refused naming the Int32 node: {refused:?}"
        );
    }

    #[test]
    fn a_word_reader_of_an_int32_node_inside_the_word_exact_range_reads_its_value() {
        let (program, _, reader) = retag(<i32 as Element>::DTYPE);
        let named: [(&str, &[ConstantLiteral]); 1] = [("x", &[1000.0])];

        let evaluated = evaluate_named(&program, &[], &named, &[reader]).expect("the reader runs");

        let (read, _) = evaluated.get(reader).expect("the reader is held");
        assert_eq!(read, [1000.0]);
        assert_ne!(read, [1001.0]);
    }

    #[test]
    fn a_fraction_retagged_to_int32_still_declines_to_the_word_path_and_is_refused() {
        let (program, node, _) = retag(<i32 as Element>::DTYPE);
        let named: [(&str, &[ConstantLiteral]); 1] = [("x", &[2.5])];

        let refused = evaluate_named(&program, &[], &named, &[node]);

        assert!(
            matches!(refused, Err(TensorError::NotRepresentable { node: named, .. }) if named == node),
            "2.5 stored to Int32 must be refused naming the node: {refused:?}"
        );
    }
}
