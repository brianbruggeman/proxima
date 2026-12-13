//! The CPU step plan bound through the shared stage. `proxima_tensor::cpu::CpuStepPlan` binds
//! with a supplied binder; this module supplies [`replan`] under exactly
//! [`Executes::CPU`], the stage Metal, CUDA/HIP and WGSL bind through (`crate::bind_plan`).

use proxima_numeric::NumericPolicy;
use proxima_tensor::bind::{LeafFormats, SymbolsTemplate};
use proxima_tensor::cpu::{CpuStepPlan, StepOptions};
use proxima_tensor::{
    BoundOp, Executes, NodeId, Op, Shapes, TensorError, correct_packed_matmul_layouts,
};

use crate::bind_plan::{BindConfig, replan};

/// [`replan`], the stage's one rebind entry, under [`Executes::CPU`] with the step's own fusion
/// switches: shapes at `symbols` (through the plan's learned `template` when it has one), then
/// the bind and lower. Returns the lowered ops and the [`Shapes`] they were bound against, so
/// the caller never infers for the bind; Metal and CUDA rebind through the same entry.
///
/// # Errors
/// [`TensorError`] from inference or the bind.
pub fn cpu_step_binder(
    program: &[Op],
    symbols: &[u64],
    outputs: &[NodeId],
    options: StepOptions,
    formats: &LeafFormats,
    template: Option<&SymbolsTemplate>,
) -> Result<(Vec<BoundOp>, Shapes), TensorError> {
    let config = BindConfig::new(options.numeric_policy, options.allow_fusion, formats)
        .with_fused_cached_attention(options.fuse_cached_attention);
    let (bound, shapes, _) = replan(
        program,
        symbols,
        outputs,
        &config,
        &Executes::CPU,
        template,
        |_| Ok::<(), TensorError>(()),
    )?;
    Ok((bound.resolved, shapes))
}

/// Brings ops a refit patched to what [`cpu_step_binder`] produces: the shared layout
/// correction and [`lower`](crate::lowering::lower), both idempotent on ops the binder finished.
///
/// # Errors
/// A packed operand whose axis roles its contraction does not determine.
pub fn cpu_step_finish(ops: &mut [BoundOp], policy: NumericPolicy) -> Result<(), TensorError> {
    correct_packed_matmul_layouts(ops)?;
    crate::lowering::lower(ops, policy, &Executes::CPU);
    Ok(())
}

/// A [`CpuStepPlan`] that binds through [`cpu_step_binder`] and finishes refit patches with
/// [`cpu_step_finish`]; every construction site uses it.
#[must_use]
pub fn cpu_step_plan(policy: NumericPolicy) -> CpuStepPlan {
    CpuStepPlan::new_bound(policy, cpu_step_binder, cpu_step_finish)
}
