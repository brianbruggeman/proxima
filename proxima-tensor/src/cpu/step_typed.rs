use super::*;

/// The word inputs of one step, each a block named after its leaf.
pub type NamedBlocks<'feed> = &'feed [(&'feed str, QuantizedBlock<'feed>)];

/// The typed inputs of one step, each a [`TypedBuffer`] named after its leaf.
pub type TypedFeeds<'feed> = &'feed [(&'feed str, &'feed TypedBuffer)];

impl CpuStepPlan {
    /// [`Self::execute`] with some inputs fed as [`TypedBuffer`]s, the typed feeds
    /// [`evaluate_named_exact`] takes: a feed is held in its own element row, never narrowed to a
    /// word, so an integer past the word's significand reaches an integer row as it is. A typed
    /// buffer whose dtype is not its leaf's, or whose name no leaf carries, is refused by name.
    ///
    /// # Errors
    /// [`TensorError::UnboundInputName`], [`TensorError::FormatMismatch`] and every error
    /// [`Self::execute`] raises.
    pub fn execute_typed(
        &mut self,
        program: (&[Op], u64),
        shape: (&[u64], &[NodeId]),
        (named, typed): (NamedBlocks<'_>, TypedFeeds<'_>),
        scratch: &mut BufferPools,
        expert_sources: Option<&BTreeMap<NodeId, ExpertSource<'_>>>,
    ) -> Result<Evaluated, TensorError> {
        let (ops, program_key) = program;
        let (symbols, outputs) = shape;
        let words = typed_words(ops, typed)?;
        let fed = fed_with_words(named, &words);
        let blocks = resolve_named_blocks_with_experts(ops, &fed, expert_sources)?;
        self.settle(ops, program_key, symbols, outputs, &blocks)?;
        let state = self.state.as_ref().ok_or(TensorError::Empty)?;
        let mut inputs = bind_step_blocks(ops, &state.prepared.shapes, &blocks, &mut scratch.1)?;
        inputs.typed = typed.to_vec();
        materialize_step_inputs(ops, &state.prepared, &mut inputs, &mut scratch.0)?;
        run_prepared_step(
            &state.prepared,
            ops,
            inputs,
            scratch,
            expert_sources,
            None,
            #[cfg(feature = "instrument")]
            0,
        )
    }
}
