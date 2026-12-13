use super::*;
use proxima_tensor::TypedBuffer;

/// [`execute_plan_named`] with some inputs fed as [`TypedBuffer`]s, the typed feeds
/// `proxima_tensor::cpu::evaluate_named_exact` takes: a typed input is held in its own element
/// row and never narrowed to a word. `named` carries the word inputs; the plan was built with a
/// block for every input, a typed one included, so planning sees every leaf.
///
/// Composes [`CpuStepPlan::execute_typed`], so it keeps the plan's bound step. Only an
/// unconfigured CPU plan takes typed feeds; a device plan has no typed input buffer.
///
/// # Errors
/// [`BackendError::UnsupportedConstraint`] naming the plan that cannot take typed feeds, and
/// every error [`execute_plan_named`] raises.
pub fn execute_plan_named_typed(
    plan: &mut Plan,
    named: &[(&str, QuantizedBlock<'_>)],
    typed: &[(&str, &TypedBuffer)],
) -> Result<Evaluated, BackendError> {
    match plan {
        Plan::Cpu(cpu_plan) => execute_plan_typed_cpu(cpu_plan, named, typed),
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Plan::Metal(_) => Err(typed_feed_refused("metal")),
        #[cfg(feature = "wgpu-backend")]
        Plan::Wgpu(_) => Err(typed_feed_refused("wgpu")),
        #[cfg(feature = "cuda-driver")]
        Plan::Cuda(_) => Err(typed_feed_refused("cuda")),
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(_) => Err(typed_feed_refused("rocm")),
    }
}

fn execute_plan_typed_cpu(
    plan: &mut CpuPlan,
    named: &[(&str, QuantizedBlock<'_>)],
    typed: &[(&str, &TypedBuffer)],
) -> Result<Evaluated, BackendError> {
    if plan.execution_config.is_some() {
        return Err(BackendError::UnsupportedConstraint {
            backend: "cpu",
            field: "typed inputs",
            reason: "a configured cpu plan binds word inputs only",
        });
    }
    Ok(plan.step.execute_typed(
        (&plan.program, 0),
        (&plan.symbols, &plan.outputs),
        (named, typed),
        &mut plan.free_buffers,
        None,
    )?)
}

#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    feature = "wgpu-backend",
    feature = "cuda-driver"
))]
fn typed_feed_refused(backend: &'static str) -> BackendError {
    BackendError::UnsupportedConstraint {
        backend,
        field: "typed inputs",
        reason: "a device plan has no typed input buffer",
    }
}
