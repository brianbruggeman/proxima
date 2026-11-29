use proxima_tensor::{Executes, Form, ReduceLimits};

#[cfg(feature = "metal-tiled-gemm")]
use super::with_contraction_grants;

/// What the Metal renderer executes, as the value the binder admits fusions by.
///
/// Composes [`proxima_tensor::Executes`], the same value `crate::cuda::executes`
/// builds for CUDA, so the binder reads one shape for every backend. Each grant
/// mirrors an arm of `crate::msl::emit_and_classify`'s kind match:
/// `CachedAttention`, `WholeAttention` (the per-row static and single-range
/// forms; `CachedAttentionWholePlanesNotSupported` refuses the rest),
/// `CachedSoftmaxWeights`, `ElementwiseTwin`,
/// `GatedDeltaNet`, `MoeTopK` and `TopFractionSelect` have renderers
/// unconditionally; `RoundBatchedReduce` renders only with
/// `metal-moe-mul-mat-id` (the other arm returns `EpilogueNotSupported`);
/// `BlockQuantize` returns `BlockQuantizeNotSupported`, so it is not granted.
/// The reduce epilogue forms are rendered inside `render_reduce`.
///
/// It lives beside the renderer, not the driver, because the emit entries lower an
/// unlowered op with it and the renderer builds without the macOS driver.
#[must_use]
pub fn executes() -> Executes {
    let granted = Executes::BASE
        .with(Form::ElementwiseTwin)
        .with(Form::ReduceEpilogue)
        .with(Form::ReduceBroadcastEpilogue)
        .with(Form::CachedAttention)
        .with(Form::WholeAttention)
        .with(Form::CachedSoftmaxWeights)
        .with(Form::AttentionSink)
        .with(Form::GatedDeltaNet)
        .with(Form::MoeTopK)
        .with(Form::TopFractionSelect)
        .with_reduce(ReduceLimits {
            tree_width: u32::try_from(crate::sized::SIMD_WIDTH).ok(),
            min_fold_len: crate::sized::COOPERATIVE_REDUCE_MIN_LEN,
            serial_below_len: crate::sized::COOPERATIVE_SERIAL_BELOW_LEN,
            serial_min_outputs: crate::sized::COOPERATIVE_SERIAL_MIN_OUTPUTS,
            serial_only: false,
        });
    let granted = if cfg!(feature = "metal-moe-mul-mat-id") {
        granted.with(Form::RoundBatchedReduce)
    } else {
        granted
    };
    #[cfg(feature = "metal-tiled-gemm")]
    {
        with_contraction_grants(granted)
    }
    #[cfg(not(feature = "metal-tiled-gemm"))]
    {
        granted
    }
}
