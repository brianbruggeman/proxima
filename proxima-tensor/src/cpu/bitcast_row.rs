use super::compute_element::ComputeElement;
use super::typed_eval::ELEMENT_ROWS;
use super::*;
use crate::Layout;
use crate::op::ConstantLiteral;

/// The widest element a bitcast carries: [`ConstantValue`] holds the bits of one element.
const BITS_WORD_BYTES: usize = core::mem::size_of::<u64>();

/// Where a bitcast left its node: its exact words for the word buffers, or only a row the word
/// cannot hold (the wide table, or an exact element past the word's exact range).
pub(super) enum Placed {
    Words(Vec<ConstantLiteral>),
    Held,
}

/// Whether `computed` reads its single operand of `source_len` elements at offset zero in
/// row-major order, whatever its body, so output `index` reads the operand's element `index`.
pub(super) fn reads_row_major(computed: &BoundOp, layout: &Layout, source_len: usize) -> bool {
    source_len == computed.output_len()
        && layout.base == 0
        && layout.strides.len() == computed.extents.len()
        && layout
            .strides
            .iter()
            .zip(&computed.extents)
            .rev()
            .try_fold(1_i64, |expected, (&stride, &extent)| {
                (stride == expected).then_some(expected * extent as i64)
            })
            .is_some()
}

/// Runs a bitcast node: reads the source from the table its planned row names (the word buffers,
/// the exact table, or the wide table), reinterprets each element's bits through the element
/// rows ([`TypedBuffer::bit_values`], [`TypedBuffer::from_bit_values`]) with no value passing
/// through a word, and writes the result to the table the node's own row names. `None` when the
/// node holds no bitcast step, so the evaluator's ordinary paths run it.
///
/// A source or target no row holds, a bitcast fused into a longer body, an operand read through a
/// map other than row-major order, and an element wider than the bits a [`ConstantValue`] holds
/// are each refused by name rather than approximated.
pub(super) fn run<B, E>(
    computed: &BoundOp,
    element: ComputeElement,
    buffers: &mut [Option<B>],
    exact: &mut [Option<TypedBuffer>],
    wide: &mut Vec<Option<Cow<'static, [E]>>>,
    node_elements: &[ComputeElement],
) -> Result<Option<Placed>, TensorError>
where
    B: Deref<Target = [ConstantLiteral]>,
    E: Element,
{
    let BoundOpKind::Elementwise { body, operands } = &computed.kind else {
        return Ok(None);
    };
    if !body.steps.iter().any(|step| step.op == ScalarOp::BitCast) {
        return Ok(None);
    }
    let node = computed.node;
    let refuse = |reason| TensorError::NotLowerable { node, reason };
    let [(source, layout, None, None)] = operands.as_slice() else {
        return Err(refuse("a bitcast reads one plain operand"));
    };
    if body.steps.len() != 1 {
        return Err(refuse(
            "a bitcast is its own node, never a step of a longer body",
        ));
    }
    let held = source_buffer(*source, node, (buffers, exact, wide), node_elements)?;
    if held.dtype().size_bytes() > BITS_WORD_BYTES || computed.dtype.size_bytes() > BITS_WORD_BYTES
    {
        return Err(refuse(
            "a bitcast element wider than 64 bits has no bit codec",
        ));
    }
    if !reads_row_major(computed, layout, held.len()) {
        return Err(refuse("a bitcast reads its operand in row-major order"));
    }
    let bits = held
        .bit_values()
        .ok_or_else(|| refuse("a bitcast source dtype has no element row"))?;
    let reinterpreted = TypedBuffer::from_bit_values(computed.dtype, &bits)
        .ok_or_else(|| refuse("a bitcast target dtype has no element row"))?;
    place(computed, element, reinterpreted, (buffers, exact, wide)).map(Some)
}

type Tables<'table, B, E> = (
    &'table mut [Option<B>],
    &'table mut [Option<TypedBuffer>],
    &'table mut Vec<Option<Cow<'static, [E]>>>,
);

// the source's row comes from the program's node plan, since an input leaf is no bound op
fn source_buffer<B, E>(
    source: NodeId,
    node: NodeId,
    (buffers, exact, wide): Tables<'_, B, E>,
    node_elements: &[ComputeElement],
) -> Result<TypedBuffer, TensorError>
where
    B: Deref<Target = [ConstantLiteral]>,
    E: Element,
{
    let index = source.0 as usize;
    let missing = || TensorError::SlotMissing { node: source };
    let planned = node_elements
        .get(index)
        .copied()
        .ok_or(TensorError::NotLowerable {
            node,
            reason: "a bitcast source has no planned element row",
        })?;
    let words = buffers.get(index).and_then(Option::as_deref);
    match planned {
        ComputeElement::Word => words
            .map(|held| ConstantLiteral::wrap(held.to_vec()))
            .ok_or_else(missing),
        row if row.is_wide() => match wide.get(index).and_then(Option::as_deref) {
            Some(held) => Ok(E::wrap(held.to_vec())),
            None => words
                .map(|held| E::wrap(held.iter().map(|&word| E::from_literal(word)).collect()))
                .ok_or_else(missing),
        },
        ComputeElement::Exact(row) => {
            if let Some(held) = exact.get(index).and_then(Option::as_ref) {
                return Ok(held.clone());
            }
            let mut stored = words.ok_or_else(missing)?.to_vec();
            let mut slot = None;
            (ELEMENT_ROWS[usize::from(row)].store)(source, &mut stored, &mut slot)?;
            slot.ok_or_else(missing)
        }
        ComputeElement::Layout(_) => Err(TensorError::NotLowerable {
            node,
            reason: "a bitcast source in a layout row has no bit codec",
        }),
    }
}

// the node's own row decides the table it lands in, the way the row's ordinary run would store it
fn place<B, E>(
    computed: &BoundOp,
    element: ComputeElement,
    reinterpreted: TypedBuffer,
    (buffers, exact, wide): Tables<'_, B, E>,
) -> Result<Placed, TensorError>
where
    B: Deref<Target = [ConstantLiteral]>,
    E: Element,
{
    let node = computed.node;
    let index = node.0 as usize;
    let refuse = |reason| TensorError::NotLowerable { node, reason };
    match element {
        ComputeElement::Word => reinterpreted
            .to_words()
            .map(Placed::Words)
            .ok_or_else(|| refuse("a bitcast target has no word form")),
        row if row.is_wide() => {
            let values = E::unwrap_owned(reinterpreted)
                .map_err(|_| refuse("a bitcast target row does not match the wide table"))?;
            if wide.is_empty() {
                wide.resize(buffers.len(), None);
            }
            let slot = wide
                .get_mut(index)
                .ok_or(TensorError::SlotMissing { node })?;
            *slot = Some(Cow::Owned(values));
            Ok(Placed::Held)
        }
        ComputeElement::Exact(_) => {
            let words = reinterpreted
                .words_are_exact()
                .then(|| reinterpreted.to_words())
                .flatten();
            let slot = exact
                .get_mut(index)
                .ok_or(TensorError::SlotMissing { node })?;
            *slot = Some(reinterpreted);
            match words {
                Some(held) => Ok(Placed::Words(held)),
                None => {
                    buffers.get_mut(index).and_then(Option::take);
                    Ok(Placed::Held)
                }
            }
        }
        ComputeElement::Layout(_) => {
            Err(refuse("a bitcast target in a layout row has no bit codec"))
        }
    }
}
