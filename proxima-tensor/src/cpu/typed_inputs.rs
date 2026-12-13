use super::compute_element::ComputeElement;
use super::*;
use crate::op::ConstantLiteral;

/// An input node a typed feed bound, with the word slot length it gave up when the word table
/// cannot hold the feed exactly.
pub(super) type FedInput = (NodeId, Option<usize>);

/// The three tables an input is bound into: the word table, its exact sibling and the wide table.
pub(super) type InputTables<'table, B, E> = (
    &'table mut [Option<B>],
    &'table mut [Option<TypedBuffer>],
    &'table mut Vec<Option<Cow<'static, [E]>>>,
);

/// The input leaf `program` names `name`.
pub(super) fn node_named(program: &[Op], name: &str) -> Option<NodeId> {
    program
        .iter()
        .position(|leaf| matches!(leaf, Op::Input { .. }) && leaf.name() == Some(name))
        .map(|index| NodeId(index as u32))
}

/// Binds each typed feed into its own table: a wide-row buffer into the wide table, where the wide
/// row reads its inputs, any other buffer into the exact table. A buffer whose words are not exact
/// gives up its word slot, so a word reader is refused by name instead of reading a rounded value.
/// `node_of` names the leaf a feed is bound to; the one binder both CPU loops share
/// ([`evaluate_named_exact`]'s arena and [`CpuStepPlan::execute_typed`]'s step).
///
/// # Errors
/// [`TensorError::UnboundInputName`] for a name `node_of` does not know,
/// [`TensorError::SlotMissing`] for a node the tables do not reach.
pub(super) fn bind_typed_inputs<B, V, E>(
    (buffers, exact, wide): InputTables<'_, B, E>,
    node_of: impl Fn(&str) -> Option<NodeId>,
    typed: &[(&str, &TypedBuffer)],
    fed: &mut Vec<FedInput>,
) -> Result<(), TensorError>
where
    B: core::ops::Deref<Target = [V]>,
    E: Element,
{
    for (name, buffer) in typed {
        let node =
            node_of(name).ok_or_else(|| TensorError::UnboundInputName((*name).to_string()))?;
        let index = node.0 as usize;
        if ComputeElement::of(buffer.dtype()).is_wide()
            && hold_wide(wide, buffers.len(), index, buffer)
        {
            fed.push((node, None));
            continue;
        }
        let slot = exact
            .get_mut(index)
            .ok_or(TensorError::SlotMissing { node })?;
        *slot = Some((*buffer).clone());
        let given_up = match buffer.words_are_exact() {
            true => None,
            false => buffers
                .get_mut(index)
                .and_then(Option::take)
                .map(|words| words.len()),
        };
        fed.push((node, given_up));
    }
    Ok(())
}

/// Each typed feed's words, read through its dtype's element row: the word block a step binds
/// beside the typed buffer, so a reader that can take the value as a word still finds one.
///
/// # Errors
/// [`TensorError::UnboundInputName`] for a name no leaf carries, [`TensorError::FormatMismatch`]
/// for a dtype that is not the leaf's, [`TensorError::SlotMissing`] for a dtype no element row backs.
pub(super) fn typed_words<'name>(
    program: &[Op],
    typed: &[(&'name str, &TypedBuffer)],
) -> Result<Vec<(&'name str, Vec<ConstantLiteral>)>, TensorError> {
    typed
        .iter()
        .map(|(name, buffer)| {
            let node = exact_input_node(program, name, buffer)?;
            let words = buffer.to_words().ok_or(TensorError::SlotMissing { node })?;
            Ok((*name, words))
        })
        .collect()
}

/// `named` with each typed feed's words in front of it; `named` itself when nothing is typed, so
/// a word-only step allocates nothing here.
pub(super) fn fed_with_words<'feed>(
    named: &'feed [(&'feed str, QuantizedBlock<'feed>)],
    words: &'feed [(&'feed str, Vec<ConstantLiteral>)],
) -> Cow<'feed, [(&'feed str, QuantizedBlock<'feed>)]> {
    if words.is_empty() {
        return Cow::Borrowed(named);
    }
    let held = words
        .iter()
        .map(|(name, values)| (*name, QuantizedBlock::from(values.as_slice())));
    Cow::Owned(held.chain(named.iter().copied()).collect())
}

/// Holds a wide-row `buffer` in the wide table instead of the exact table. `false` when the
/// buffer is not the table's element.
fn hold_wide<E: Element>(
    wide: &mut Vec<Option<Cow<'static, [E]>>>,
    program_len: usize,
    index: usize,
    buffer: &TypedBuffer,
) -> bool {
    let Some(values) = E::unwrap_block(buffer) else {
        return false;
    };
    if wide.is_empty() {
        wide.resize(program_len, None);
    }
    match wide.get_mut(index) {
        Some(slot) => {
            *slot = Some(Cow::Owned(values.to_vec()));
            true
        }
        None => false,
    }
}
