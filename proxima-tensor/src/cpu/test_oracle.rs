//! The tests' oracle: the f32 evaluator family with [`bind_step_ops`] baked in as its binder.
//!
//! Every library entry takes the stage binder as its trailing parameter (`*_with_binder`); a test
//! that wants the tensor crate's own default bind calls the same-name wrapper here. No library
//! build compiles this file: it exists under `cfg(any(test, feature = "test-support"))` only, and
//! the live comparison against `omega`'s `cpu_step_binder` is `omega`'s `cpu_bind_differential`.

use core::num::NonZeroUsize;

use super::*;
use crate::op::ConstantLiteral;
#[cfg(feature = "config")]
use crate::spec::{NamedTensor, ProgramSpec};

/// [`evaluate_with_binder`] under [`bind_step_ops`].
pub fn evaluate(
    program: &[Op],
    symbols: &[u64],
    blocks: &[&[ConstantLiteral]],
    outputs: &[NodeId],
) -> Result<Evaluated, TensorError> {
    evaluate_with_binder(program, symbols, blocks, outputs, bind_step_ops)
}

/// [`evaluate_with_scratch_with_binder`] under [`bind_step_ops`].
pub fn evaluate_with_scratch(
    program: &[Op],
    symbols: &[u64],
    blocks: &[&[ConstantLiteral]],
    outputs: &[NodeId],
    pools: &mut BufferPools,
) -> Result<Evaluated, TensorError> {
    evaluate_with_scratch_with_binder(program, symbols, blocks, outputs, pools, bind_step_ops)
}

/// [`evaluate_parallel_with_binder`] under [`bind_step_ops`].
pub fn evaluate_parallel(
    program: &[Op],
    symbols: &[u64],
    blocks: &[&[ConstantLiteral]],
    outputs: &[NodeId],
    workers: NonZeroUsize,
) -> Result<Evaluated, TensorError> {
    evaluate_parallel_with_binder(program, symbols, blocks, outputs, workers, bind_step_ops)
}

/// [`evaluate_typed_with_binder`] under [`bind_step_ops`].
pub fn evaluate_typed(
    program: &[Op],
    symbols: &[u64],
    blocks: &[TypedBuffer],
    outputs: &[NodeId],
) -> Result<Vec<TypedRow<TypedBuffer>>, TensorError> {
    evaluate_typed_with_binder(program, symbols, blocks, outputs, bind_step_ops)
}

/// [`evaluate_named_with_binder`] under [`bind_step_ops`].
pub fn evaluate_named(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, &[ConstantLiteral])],
    outputs: &[NodeId],
) -> Result<Evaluated, TensorError> {
    evaluate_named_with_binder(program, symbols, named, outputs, bind_step_ops)
}

/// [`evaluate_named_exact_with_binder`] under [`bind_step_ops`].
pub fn evaluate_named_exact(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, &[ConstantLiteral])],
    exact_and_outputs: (&[(&str, &TypedBuffer)], &[NodeId]),
) -> Result<Evaluated, TensorError> {
    evaluate_named_exact_with_binder(program, symbols, named, exact_and_outputs, bind_step_ops)
}

/// [`evaluate_named_operands_with_binder`] under [`bind_step_ops`].
pub fn evaluate_named_operands(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'_>)],
    outputs: &[NodeId],
) -> Result<Evaluated, TensorError> {
    evaluate_named_operands_with_binder(program, symbols, named, outputs, bind_step_ops)
}

/// [`build_static_arena_with_binder`] under [`bind_step_ops`].
pub fn build_static_arena(
    program: &[Op],
    symbols: &[u64],
    outputs: &[NodeId],
) -> Result<StaticArena, TensorError> {
    build_static_arena_with_binder(program, symbols, outputs, bind_step_ops)
}

/// [`build_static_arena_with_constants_and_binder`] under [`bind_step_ops`].
pub fn build_static_arena_with_constants(
    program: &[Op],
    symbols: &[u64],
    outputs: &[NodeId],
    constant_inputs: &[(&str, &[ConstantLiteral])],
) -> Result<StaticArena, TensorError> {
    build_static_arena_with_constants_and_binder(
        program,
        symbols,
        outputs,
        constant_inputs,
        bind_step_ops,
    )
}

/// [`plan_trace_named_with_binder`] under [`bind_step_ops`].
pub fn plan_trace_named(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, &[ConstantLiteral])],
    outputs: &[NodeId],
) -> Result<Vec<PlanDecision>, TensorError> {
    plan_trace_named_with_binder(program, symbols, named, outputs, bind_step_ops)
}

#[cfg(feature = "config")]
impl ProgramSpec {
    /// [`ProgramSpec::evaluate_cpu_with_binder`] under [`bind_step_ops`].
    pub fn evaluate_cpu(
        &self,
        inputs: &[(&str, &[ConstantLiteral])],
    ) -> Result<Vec<NamedTensor>, TensorError> {
        self.evaluate_cpu_with_binder(inputs, bind_step_ops)
    }
}
