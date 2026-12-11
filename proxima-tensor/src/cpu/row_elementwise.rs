use super::typed_eval::{
    Element, TypedBuffer, exact_integer_word, run_elementwise_typed, run_reduce_typed,
};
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

/// Runs an elementwise node, or a reduce accumulating in `T`, through `T`'s own program and stores the result in its exact slot,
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
    match &computed.kind {
        BoundOpKind::Reduce { .. } => run_reduce_typed::<T>(computed, &table, &[], &mut output)?,
        _ => run_elementwise_typed::<T>(computed, &table, &[], &mut output)?,
    }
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

    const OPERAND_NAMES: [&str; 2] = ["left", "right"];

    fn bitwise_program(dtype: DType, body: ScalarOp, arity: usize) -> (Vec<Op>, NodeId) {
        let mut program = Vec::new();
        let operands: Vec<(NodeId, &str)> = OPERAND_NAMES[..arity]
            .iter()
            .map(|name| {
                let leaf = input_leaf(&mut program, WORD, vec![Extent::Static(1)], name);
                let held = elementwise(&mut program, dtype, ScalarOp::Identity, &[(leaf, "s->s")])
                    .expect("retag builds");
                (held, "s->s")
            })
            .collect();
        let node = elementwise(&mut program, dtype, body, &operands).expect("bitwise builds");
        (program, node)
    }

    fn bitwise(dtype: DType, body: ScalarOp, words: &[ConstantLiteral]) -> TypedBuffer {
        let (program, node) = bitwise_program(dtype, body, words.len());
        let named: Vec<(&str, &[ConstantLiteral])> = OPERAND_NAMES
            .iter()
            .zip(words.chunks(1))
            .map(|(name, word)| (*name, word))
            .collect();
        let evaluated =
            evaluate_named(&program, &[], &named, &[node]).expect("a bitwise node runs");
        evaluated
            .get_typed(node)
            .expect("the output is held")
            .0
            .clone()
    }

    #[test]
    fn int32_and_or_xor_past_two_to_the_24_are_computed_in_the_row() {
        let wide = <i32 as Element>::DTYPE;
        let words = [1_073_741_952.0, 1_073_742_080.0];

        let and = bitwise(wide, ScalarOp::And, &words);
        let either = bitwise(wide, ScalarOp::Or, &words);
        let xor = bitwise(wide, ScalarOp::Xor, &words);

        assert_eq!(and, TypedBuffer::Int32(vec![1_073_741_824]));
        assert_eq!(either, TypedBuffer::Int32(vec![1_073_742_208]));
        assert_eq!(xor, TypedBuffer::Int32(vec![384]));
        assert_ne!(and, TypedBuffer::Int32(vec![1_073_741_825]));
    }

    #[test]
    fn int32_not_of_a_value_past_two_to_the_24_is_its_complement() {
        let held = bitwise(<i32 as Element>::DTYPE, ScalarOp::Not, &[1_073_741_952.0]);

        assert_eq!(held, TypedBuffer::Int32(vec![-1_073_741_953]));
        assert_ne!(held, TypedBuffer::Int32(vec![-1_073_741_952]));
    }

    #[test]
    fn a_shift_by_the_top_bit_and_by_the_width_follows_the_format() {
        let wide = <i32 as Element>::DTYPE;
        let top = bitwise(wide, ScalarOp::ShiftLeft, &[1.0, 31.0]);
        let sign_filled = bitwise(wide, ScalarOp::ShiftRight, &[-2_147_483_648.0, 31.0]);
        let past_width = bitwise(wide, ScalarOp::ShiftLeft, &[1.0, 32.0]);

        assert_eq!(top, TypedBuffer::Int32(vec![i32::MIN]));
        assert_eq!(sign_filled, TypedBuffer::Int32(vec![-1]));
        assert_eq!(past_width, TypedBuffer::Int32(vec![0]));
        assert_ne!(top, TypedBuffer::Int32(vec![0]));
    }

    #[test]
    fn an_unsigned_right_shift_by_the_width_is_zero_not_the_top_bit() {
        let held = bitwise(
            <u32 as Element>::DTYPE,
            ScalarOp::ShiftRight,
            &[2_147_483_648.0, 32.0],
        );

        assert_eq!(held, TypedBuffer::UInt32(vec![0]));
        assert_ne!(held, TypedBuffer::UInt32(vec![1]));
    }

    #[test]
    fn a_negative_signed_right_shift_by_the_width_is_the_sign_fill() {
        let held = bitwise(
            <i32 as Element>::DTYPE,
            ScalarOp::ShiftRight,
            &[-2_147_483_648.0, 32.0],
        );

        assert_eq!(held, TypedBuffer::Int32(vec![-1]));
        assert_ne!(held, TypedBuffer::Int32(vec![0]));
    }

    #[test]
    fn a_positive_signed_right_shift_by_the_width_is_zero() {
        let held = bitwise(
            <i32 as Element>::DTYPE,
            ScalarOp::ShiftRight,
            &[1_073_741_824.0, 32.0],
        );

        assert_eq!(held, TypedBuffer::Int32(vec![0]));
        assert_ne!(held, TypedBuffer::Int32(vec![-1]));
    }

    #[test]
    fn an_unsigned_shift_right_is_logical() {
        let held = bitwise(
            <u32 as Element>::DTYPE,
            ScalarOp::ShiftRight,
            &[2_147_483_648.0, 31.0],
        );

        assert_eq!(held, TypedBuffer::UInt32(vec![1]));
        assert_ne!(held, TypedBuffer::UInt32(vec![u32::MAX]));
    }

    #[test]
    fn a_bitwise_body_over_word_operands_is_refused_naming_the_format() {
        let (program, node) = bitwise_program(WORD, ScalarOp::And, 2);
        let named: [(&str, &[ConstantLiteral]); 2] = [("left", &[1.0]), ("right", &[3.0])];

        let refused = evaluate_named(&program, &[], &named, &[node]);

        assert!(
            matches!(refused, Err(TensorError::UnsupportedScalarOp { op: ScalarOp::And, dtype, .. }) if dtype == WORD),
            "a word operand must be refused naming its format: {refused:?}"
        );
    }
}
