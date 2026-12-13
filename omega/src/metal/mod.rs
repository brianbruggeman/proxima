//! The Metal execution driver: runs an [`omega::emit`](crate::emit)-produced
//! [`Kernel`] on a real GPU and proves it agrees with
//! [`proxima_tensor::cpu::evaluate_with_binder`] — the piece `msl.rs`'s own doc says is
//! "the device driver's job, composed on top."
//!
//! # Prepare pipeline
//!
//! [`execute`] mirrors [`proxima_tensor::cpu::evaluate_with_binder`]'s semantics
//! exactly, over the same public API that function itself is built from:
//! [`proxima_tensor::infer`] resolves shapes and symbols, [`proxima_tensor::bind()`]
//! produces the flat [`BoundOp`] sequence (with `Reduce(Elementwise)` fusion already
//! decided), and per-nest buffer retirement is recomputed from that sequence
//! the same way `cpu::evaluate` itself does, through the shared
//! [`proxima_tensor::node_retirement`] — a node's
//! device buffer is freed the moment nothing later in the sequence reads it.
//! What differs is only the last mile: instead of interpreting a `BoundOp` with
//! nested loops, each one is emitted to MSL, compiled (or reused from cache),
//! and dispatched.
//!
//! # Uniforms packing
//!
//! `msl.rs` never bakes a `BoundOp`'s concrete extents/strides/bases into
//! source text — they are read at kernel runtime out of a `constant
//! Uniforms&` buffer whose MSL struct layout is rendered field-by-field in
//! `crate::msl::render_elementwise`, `render_reduce`
//! and `render::scan`. Every field in all three is
//! MSL `long` (an 8-byte, 8-byte-aligned integer) or an array of `long`, so
//! there is no interior struct padding to reason about: packing is a flat
//! concatenation of `i64`s in the exact field order those functions emit.
//! `pack_elementwise_uniforms`, `pack_reduce_uniforms` and
//! `pack_scan_uniforms` each carry a comment pointing at the struct
//! declaration they mirror, byte for byte.
//!
//! # Execution model
//!
//! One `MTLCommandBuffer` AND one `MTLComputeCommandEncoder` per [`execute`]
//! call: every `BoundOp` in `prepared.resolved` is encoded, in program
//! order, into that SAME encoder (see `encode_op`'s call site), the encoder
//! is `endEncoding()`d exactly once after the loop, and only then is the
//! command buffer `commit()`ted and `waitUntilCompleted()` exactly once, in
//! [`execute`]. Every expression used to pay a full CPU<->GPU round trip;
//! batching means only the genuine program outputs (`finish`'s
//! `effective_outputs`) ever cross back to the host, and intermediates
//! never do (they already didn't — `device_buffers` keeps them
//! GPU-resident between ops; what changes here is that the CPU no longer
//! blocks between ops either).
//!
//! Ordering is guaranteed, not assumed: `computeCommandEncoder()` (no
//! dispatch-type argument) defaults to `MTLDispatchTypeSerial`, so the
//! encoder's dispatches execute in encode order, and a later op reading a
//! buffer an earlier op wrote sees that write because every buffer here
//! comes from `device.newBuffer*` (see `allocate_buffer`, `upload_block`)
//! with `MTLResourceOptions::StorageModeShared` only — never
//! `HazardTrackingModeUntracked` — and a buffer's `hazardTrackingMode` for
//! any resource created directly from a device (as opposed to a heap)
//! defaults to tracked (`objc2-metal-0.3.2`'s
//! `src/generated/MTLResource.rs:326-329`: "Resources created from heaps
//! are by default untracked, whereas resources created from the device are
//! by default tracked."). That guarantee composes with [`execute`] encoding
//! `prepared.resolved` strictly in program order (the same order
//! `prepare`'s own [`proxima_tensor::node_retirement`] call already relies on for liveness), so
//! serial dispatch order plus default hazard tracking is the mechanism —
//! not an assumption that the GPU happens to serialize. This holds equally
//! for the no-copy buffers `upload_block` hands out (see "Host buffer
//! upload" below): `newBufferWithBytesNoCopy_length_options_deallocator`
//! takes the same `MTLResourceOptions`, so its hazard mode is identical.
//!
//! llama.cpp's `ggml-metal.m` at its default `n_cb=1` uses the identical
//! shape — one command buffer, one encoder per token — so encoder count is
//! not where the two runtimes' decode paths diverge: measured this
//! session, GPU kernel time is 83.2% of the decode step and orchestration
//! is 16.8%.
//!
//! Every `MTLBuffer` is `storageModeShared`: on Apple Silicon's unified
//! memory, that makes reading a result back a plain pointer read, no blit
//! pass. Compiled `MTLLibrary`/`MTLComputePipelineState` pairs are cached
//! by kernel source text within one [`execute`] call, since `msl.rs`'s own
//! module doc proves two structurally-identical `BoundOp`s emit
//! byte-identical source. `MTLCompileOptions::mathMode` is a per-[`Plan`]
//! runtime choice ([`MathMode`], set via [`Plan::set_math_mode`]), not a
//! fixed compile option: `proxima-tensor/docs/discipline.md` ROW 296
//! measured the packed-row Q4_K matvec kernel at 179.2 GB/s under `Safe`
//! and 240.9-247.3 GB/s under `Relaxed`/`Fast`, with 0-1.9e-6 parity in
//! every cell of the shape sweep either way — the "parity demands `Safe`"
//! assumption this module carried until then does not hold on the
//! evidence, and ROW 297's own bake-off (identical generated text and
//! quality across three interleaved rounds, `Relaxed` 1.20x faster
//! wall-clock steady-state) confirms it holds on the whole decode program,
//! not just one kernel -- so [`MathMode::default`] is `Relaxed`, and
//! `Safe` stays one call away for a program where it does not.
//!
//! # Gather fault reporting
//!
//! `cpu::evaluate` returns `TensorError::GatherIndexOutOfRange` when a
//! fetched index falls outside its dim's extent; a GPU kernel cannot
//! propagate a `Result`, so `msl.rs` clamps for memory safety but also
//! `atomic_fetch_max`s the offending index into a per-gather-slot `Fault`
//! buffer (see that module's doc). `encode_op` allocates and zero-fills
//! that buffer before every dispatch that gathers, but a fault buffer is
//! only CPU-visible once the whole command buffer completes, so — unlike a
//! per-op wait — [`execute`] cannot check it until after its single
//! end-of-program `waitUntilCompleted`. It then walks every op that
//! gathered, in program order, and — via `check_gather_fault` — turns the
//! first nonzero slot into the identical `TensorError` `cpu.rs` would
//! report for the same fetched index, wired through [`MetalError`]'s
//! `#[from]` so [`execute`] and `cpu::evaluate` produce `assert_eq!`-equal
//! errors. Ops after the one that would have faulted still get encoded and
//! dispatched (clamping keeps that memory-safe) — but the `Err` [`execute`]
//! returns is unaffected: everything downstream of the fault is discarded
//! the moment that `Err` propagates, so it is exactly what a fail-fast
//! per-op wait would have reported.
//!
//! # Host buffer upload
//!
//! `upload_block` is the one call on the copy of a caller-owned `&[f32]`
//! into device memory (`upload_uniforms` copies too, but a *locally
//! packed* `Vec<u8>`, not caller data, so it is out of scope here). On
//! unified memory that copy is pointless for the `Float32` path — CPU and
//! GPU already address the same DRAM — so `upload_block_as_float` takes
//! the zero-copy `newBufferWithBytesNoCopy` path whenever `data`'s pointer
//! AND byte length are both a multiple of [`page_size`] (that API's hard
//! requirement), and otherwise falls back to the copying `newBufferWithBytes`
//! path used everywhere else in this file. A `Float16` node's buffer is
//! narrowed into a freshly allocated `Vec<f16>` first (see the dtype
//! section below); that allocation is local to `upload_block_as_half` and
//! drops when it returns, so it can never take the no-copy path — doing so
//! would hand Metal a dangling pointer the instant the function returns,
//! since no deallocator callback is wired to keep the `Vec` alive for the
//! GPU's sake. `Float16` uploads therefore always copy. Which path ran is
//! never silent: [`NOCOPY_BUFFER_UPLOADS`] / [`COPYING_BUFFER_UPLOADS`]
//! (`proxima_telemetry::metric::Counter`, the same instrument
//! `proxima_tensor::instrument` already uses) are incremented on every
//! real call, so a caller — or this driver's own test suite — can read back
//! what fraction of real uploads actually took the no-copy path instead of
//! assuming it from the code alone.
//!
//! # Resident blocks — the copying path's own cache
//!
//! "Copying uploads are deliberately not cached" (see `NOCOPY_BUFFERS`'s own
//! doc) is right for a block whose bytes genuinely change every call --
//! `ids`/`rope_cos`/`rope_sin`/the KV cache's own blocks -- because a stale
//! copy would silently serve last token's data forever. It is wrong for a
//! model's own weights: `proxima-model-interop`'s `BoundWeights::owned`/
//! `packed` are bound once at load and never mutated again, so their
//! `(pointer, len)` is stable for the caller's whole process, and re-copying
//! them every token moves ~5.84 GB/token for data that never changed
//! (`proxima-tensor/docs/discipline.md` ROW 82). That distinction -- which
//! names are the caller's own static weights versus which change every step
//! -- is known to the CALLER (`generate.rs` builds `named_blocks` from two
//! structurally different sources) and destroyed the moment they flatten
//! into one `&[(&str, QuantizedBlock)]`. [`Plan::mark_resident`] hands that
//! knowledge back in: a caller-supplied name set, checked once per [`Plan`]
//! build against the program's own declared [`Op::name`]s, never against raw
//! bytes -- see that method's own doc for why NAME is safe to classify
//! against here even though `NOCOPY_BUFFERS`-style caching must never be
//! keyed on name.
//!
//! # dtype and device-buffer marshalling
//!
//! `execute`'s own host contract stays f32 in and f32 out — `blocks:
//! &[&[f32]]`, [`Evaluated`] carries `Vec<f32>` — the same contract
//! `cpu::evaluate` has, so a caller compares the two directly. What varies
//! *underneath* that contract is the device buffer each node's own dtype
//! ([`Op::dtype`]) gets: a `Float32` node uploads/allocates/reads back
//! 4-byte-per-element buffers exactly as before, but a `Float16` node's
//! buffer is 2 bytes per element — `upload_block` narrows the caller's
//! `f32` host data to `half::f16` once, at the host/device boundary, and
//! `read_back` widens it back once, at the same boundary, on the way out.
//! Every byte a dispatch's kernel actually reads or writes in between —
//! every input, every intermediate `BoundOp` output, the final result
//! buffer — is genuinely half-width; the narrowing/widening is a one-time
//! host-boundary conversion, not a disguise for still moving 4 bytes per
//! element on the GPU-resident path this feature targets. A gather's
//! `indices` node is the one exemption, exactly as in
//! `reject_unsupported_gpu_dtype`: an index value stays f32-encoded
//! regardless of its own declared dtype, matching `cpu.rs`'s own stance.

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cell::RefCell;
use core::ffi::c_void;
use core::mem::{size_of, size_of_val};
use core::ops::Deref;
use core::ptr::NonNull;
#[cfg(any(feature = "metal-buffer-pool", feature = "metal-horizontal-merge"))]
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use half::f16;
use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
#[cfg(feature = "instrument")]
use objc2_foundation::NSUInteger;
use objc2_foundation::{NSArray, NSError, NSString};
use objc2_metal::{MTLBarrierScope, MTLCommandBufferStatus, MTLDispatchType};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferDescriptor, MTLCommandBufferEncoderInfo,
    MTLCommandBufferEncoderInfoErrorKey, MTLCommandBufferErrorOption, MTLCommandEncoder,
    MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLMathMode, MTLResourceOptions, MTLSize,
};
use proxima_telemetry::counter;
use proxima_telemetry::debug;
use proxima_telemetry::error;
use proxima_telemetry::info;
use proxima_telemetry::metric::Counter;
use proxima_telemetry::trace;

#[cfg(feature = "instrument")]
use objc2_metal::{MTLCounterSampleBuffer, MTLCounterSet};
#[cfg(feature = "instrument")]
use proxima_tensor::apply_repeat_nodes;
use proxima_tensor::bind::{
    coalesce_dims, defer_retires_to_level_end, extra_output_nodes, narrow_accumulations,
    snap_to_level_starts,
};
#[cfg(feature = "twin-elementwise-fusion")]
use proxima_tensor::fuse_twin_elementwise;
#[cfg(feature = "instrument")]
use proxima_tensor::instrument::{
    OpKind, elapsed_ticks, read_ticks, record_op_kind, ticks_to_nanos,
};
#[cfg(any(not(feature = "metal-buffer-pool"), test))]
use proxima_tensor::node_last_reader;
use proxima_tensor::bind::{RowTemplate, SymbolsTemplate, apply_row_template, refresh_cached_attention, row_template, rows_enumerable};
use crate::bind_plan::{learn_shapes_template, shapes_at};
#[cfg(test)]
use proxima_tensor::infer;
use proxima_tensor::{BoundOp, BoundOpKind, Evaluated, Keep, Lookup, NodeId, Op, QuantizedBlock, Shapes, TensorError, block_node_ids, index_node_ids, node_retirement, op_read_nodes, prune_dead, refit_cached_attention_rows, resolve_named_blocks};
use proxima_numeric::{DType, NumericPolicy};

use crate::config::{DenseMmaInputLayout, ResourceConstraints, RuntimeConfig};
#[cfg(feature = "instrument")]
use crate::emit;
use crate::error::EmitError;
use crate::metal_diagnostics::MetalDiagnostics;
#[cfg(feature = "instrument")]
use crate::msl::{diagnose_dense_batched_gemm_block, diagnose_packed_row_block};
use crate::msl::{
    AttentionKernelChoice, device_scalar_token, gather_count, kernel_dispatch_shape, kernel_dispatch_shape_with_schedule,
    reduction_dims,
};
#[cfg(feature = "metal-plan-stable-buffers")]
use crate::sized::ARENA_TRANSIENT_CAP;
#[cfg(feature = "metal-buffer-pool")]
use crate::sized::OUTPUT_POOL_MAX_PER_BUCKET;
use crate::{Binding, Codec, EmitKnobs, GridSpec, Kernel};
use proxima_tensor::bind::LeafFormats;

#[macro_use]
mod device_buffers_arena_plan;
mod executes;
pub use executes::{executes, executes_for};
mod configured;
pub use configured::{
    PlacedPlanOptions, plan_named_with_config, plan_named_with_config_and_placed_inputs,
};
pub(crate) use configured::plan_configured_lowered;
#[macro_use]
mod execute_and_hazards;
mod encoded_outputs;
#[macro_use]
mod placements_execute_named;
#[macro_use]
mod dispatch_timed_and_classify;
#[macro_use]
mod prepare_uniforms_pack;
mod refit_rows;
mod wavefront_schedule;
#[macro_use]
mod pipeline_buffers_upload;
mod pipeline_disk_cache;
#[macro_use]
mod resident_nocopy_cache;
#[cfg(feature = "metal-plan-stable-buffers")]
mod shared_transient;
mod metal_context;
mod metal_device;
pub use metal_device::MetalDevice;
mod warm_resident_buffers;
#[macro_use]
mod arena_encode_dispatch_finish;
#[cfg(feature = "metal-plan-stable-buffers")]
mod arena_layout;
use arena_encode_dispatch_finish::*;
#[cfg(feature = "metal-plan-stable-buffers")]
use shared_transient::*;
#[cfg(feature = "instrument")]
pub use arena_encode_dispatch_finish::{
    CapturedDispatch, flush_gpu_caches, take_captured_dispatches, time_empty_command_buffer_gpu_ns,
};
#[cfg(feature = "metal-plan-stable-buffers")]
use arena_layout::{Allocation, lay_out_packed, lay_out_whole_slots, peak_live_bytes, serial_groups};
pub use device_buffers_arena_plan::*;
#[cfg(feature = "instrument")]
pub use dispatch_timed_and_classify::*;
pub use execute_and_hazards::*;
pub use pipeline_buffers_upload::*;
use pipeline_disk_cache::*;
pub use pipeline_disk_cache::{pipeline_disk_cache_counts, set_runtime_config};
pub use placements_execute_named::*;
use prepare_uniforms_pack::*;
pub(crate) use prepare_uniforms_pack::{RebindContext, refuse_unrenderable};
use wavefront_schedule::*;
pub use metal_context::{MetalContext, MetalContextGuard};
pub use resident_nocopy_cache::*;
pub use warm_resident_buffers::warm_resident_buffers;

/// Commits `command_buffer` and blocks until the GPU finishes it, THEN
/// checks the outcome -- `waitUntilCompleted` returning is proof the buffer
/// left the queue, never proof the dispatch it carried actually ran to
/// completion. A GPU fault, a driver timeout under heavy contention from
/// other processes sharing this device, or a canceled queue all leave
/// `status()` at `MTLCommandBufferStatusError` with every buffer this
/// command wrote left partially updated; every caller here reads that
/// output straight back afterward, so a caller that skipped this check
/// would silently return wrong bits instead of an error. Every
/// `commit()`/`waitUntilCompleted()` pair in this driver goes through this
/// function for that reason.
///
/// `diagnostics` is the caller's own account of what it encoded onto this
/// buffer -- every call site in this driver that loops over `BoundOp`s
/// before committing knows its own dispatch count and op-label range
/// (`placements_execute_named::resolved_op_label`'s own callers build
/// exactly this), so [`BufferDiagnostics::single`] is reserved for the one
/// case that is genuinely untracked, not a default every caller falls
/// through to. Costs nothing on the pass path -- six `Copy` fields, no
/// allocation.
fn commit_and_wait(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    diagnostics: BufferDiagnostics,
) -> Result<(), MetalError> {
    command_buffer.commit();
    command_buffer.waitUntilCompleted();
    check_command_buffer_status(command_buffer, diagnostics)
}

/// `PROXIMA_METAL_ENCODER_ERROR_STATUS=1` asks Metal to populate
/// `MTLCommandBufferEncoderInfo` per encoder on a fault
/// (`MTLCommandBufferErrorOption::EncoderExecutionStatus`) -- default off,
/// per Apple's own doc on that option: "enabling this error reporting
/// option may increase CPU, GPU, and/or memory overhead on some
/// platforms". [`new_labeled_command_buffer`] is the one place that reads
/// [`MetalDiagnostics::metal_encoder_error_status`]; every command buffer this
/// driver creates goes through it, so the switch is per plan, not per call site.
///
/// Requesting the option is wired all the way through -- the command
/// buffer really is created with it set, and [`check_command_buffer_status`]
/// reads the populated `MTLCommandBufferEncoderInfo` array back out of the
/// failing `NSError`'s `userInfo` (`encoder_failure_infos`) into
/// `MetalError::CommandBufferFailed`'s `encoder_infos` field, only on the
/// fault branch and only when this switch was on.
/// Every command-buffer-creating call site in this driver goes through
/// this instead of a bare `queue.commandBuffer()` -- it is what makes
/// `buffer_label` on [`MetalError::CommandBufferFailed`] non-`None` and
/// what wires [`encoder_error_status_requested`] onto the buffer Metal
/// actually schedules, both of which a bare `commandBuffer()` call cannot
/// carry after the fact (there is no `setErrorOptions` on an
/// already-created buffer; it is descriptor-only).
pub(super) fn new_labeled_command_buffer(
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    label: &str,
    diagnostics: &MetalDiagnostics,
) -> Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
    let descriptor = MTLCommandBufferDescriptor::new();
    if diagnostics.metal_encoder_error_status {
        descriptor.setErrorOptions(MTLCommandBufferErrorOption::EncoderExecutionStatus);
    }
    let command_buffer = queue.commandBufferWithDescriptor(&descriptor)?;
    command_buffer.setLabel(Some(&NSString::from_str(label)));
    Some(command_buffer)
}

/// One per `check_command_buffer_status` call, pass or fail -- lets a test
/// prove a chunked (`PROXIMA_COMMAND_BUFFER_CHUNKS`-shaped, K>1) call
/// checked EVERY committed command buffer's status, not only the last one
/// [`execute_plan_with_placements`] waits on directly. Unconditional, same
/// always-on shape as [`NOCOPY_BUFFER_UPLOADS`]/[`COPYING_BUFFER_UPLOADS`].
pub static COMMAND_BUFFER_STATUS_CHECKS: Counter =
    Counter::new("omega.metal.command_buffer_status_checks");

/// [`commit_and_wait`]'s status check alone, for the handful of call sites
/// that split `commit()`/`waitUntilCompleted()` apart to bracket host-side
/// instrumentation timing between them -- same failure this guards against,
/// just without owning the commit/wait pair itself. `diagnostics` costs
/// nothing on the pass path (six `Copy` fields, no allocation); the
/// `buffer_label` string and the structured `error!` event below are the
/// only allocation this function ever does, and only on the fault branch.
fn check_command_buffer_status(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    diagnostics: BufferDiagnostics,
) -> Result<(), MetalError> {
    counter!(COMMAND_BUFFER_STATUS_CHECKS, 1);
    if command_buffer.status() == MTLCommandBufferStatus::Error {
        let error_handle = command_buffer.error();
        let (code, log) = error_handle
            .as_deref()
            .map(|error| (error.code() as i64, nserror_description(error)))
            .unwrap_or((0, "no NSError attached".to_string()));
        let encoder_infos = if diagnostics.encoder_status_requested {
            error_handle
                .as_deref()
                .map(encoder_failure_infos)
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let buffer_label = command_buffer.label().map(|label| label.to_string());
        let gpu_start_s = command_buffer.GPUStartTime();
        let gpu_end_s = command_buffer.GPUEndTime();
        error!(
            status = MTLCommandBufferStatus::Error.0 as u64,
            code,
            chunk_index = diagnostics.chunk_index as u64,
            chunk_count = diagnostics.chunk_count as u64,
            dispatch_count = diagnostics.dispatch_count,
            first_op_label = diagnostics.first_op_label,
            last_op_label = diagnostics.last_op_label,
            buffer_label = ?buffer_label,
            gpu_start_s,
            gpu_end_s,
            encoder_status_requested = diagnostics.encoder_status_requested,
            log = %log,
            "metal command buffer failed"
        );
        return Err(MetalError::CommandBufferFailed {
            status: MTLCommandBufferStatus::Error.0 as u64,
            code,
            log,
            context: alloc::boxed::Box::new(CommandBufferFailureContext {
                chunk_index: diagnostics.chunk_index,
                chunk_count: diagnostics.chunk_count,
                dispatch_count: diagnostics.dispatch_count,
                first_op_label: diagnostics.first_op_label,
                last_op_label: diagnostics.last_op_label,
                buffer_label,
                gpu_start_s,
                gpu_end_s,
                encoder_status_requested: diagnostics.encoder_status_requested,
                encoder_infos,
            }),
        });
    }
    Ok(())
}

/// `-[MTLCommandBufferEncoderInfo label]` is nil for an unlabeled encoder, and
/// the generated objc2-metal getter panics on nil; this failure path must
/// never abort the process, so the label is read with an `Option` return.
fn encoder_info_label(
    info: &ProtocolObject<dyn MTLCommandBufferEncoderInfo>,
) -> Option<Retained<NSString>> {
    // SAFETY: `label` takes no arguments and returns an `NSString` or nil,
    // which the `Option<Retained<NSString>>` return type models.
    unsafe { msg_send![info, label] }
}

fn label_or_unlabeled(label: Option<&str>) -> String {
    label.unwrap_or("<unlabeled>").to_string()
}

/// Reads `MTLCommandBufferEncoderInfoErrorKey` out of a failing command
/// buffer's `NSError.userInfo` -- populated only when the buffer was created
/// with `MTLCommandBufferErrorOption::EncoderExecutionStatus`
/// (`encoder_error_status_requested`); Apple's own doc on that key says the
/// key is simply absent otherwise, so an empty result here is the expected
/// off-switch shape, not a parse failure.
fn encoder_failure_infos(error: &NSError) -> Vec<CommandBufferEncoderFailureInfo> {
    // SAFETY: reading an `extern "C"` static requires `unsafe`; this one is
    // immutable and Metal-framework-owned for the process lifetime.
    let key = unsafe { MTLCommandBufferEncoderInfoErrorKey };
    let Some(raw_infos) = error.userInfo().objectForKey(key) else {
        return Vec::new();
    };
    // SAFETY: `MTLCommandBufferEncoderInfoErrorKey`'s own doc guarantees the
    // value, when present, is an `NSArray` of objects conforming to
    // `MTLCommandBufferEncoderInfo` -- Metal itself is the only writer of
    // this `userInfo` entry, never this crate.
    let infos = unsafe {
        Retained::cast_unchecked::<NSArray<ProtocolObject<dyn MTLCommandBufferEncoderInfo>>>(
            raw_infos,
        )
    };
    infos
        .to_vec()
        .into_iter()
        .map(|info| CommandBufferEncoderFailureInfo {
            label: label_or_unlabeled(
                encoder_info_label(&info)
                    .map(|label| label.to_string())
                    .as_deref(),
            ),
            error_state: info.errorState().0 as i64,
        })
        .collect()
}

/// [`check_command_buffer_status`] over every command buffer a step
/// committed, in commit order -- the invariant every entry point in this
/// driver upholds: a step's outputs are read back only after EVERY command
/// buffer it committed (not only the last one waited on) has a checked,
/// non-error status. Safe to call synchronously with no additional wait:
/// command buffers on one `MTLCommandQueue` reach a terminal `status()` in
/// commit order (this module's own doc), so once the caller's own final
/// `waitUntilCompleted` has returned, every earlier entry already has one.
/// `diagnostics[i]` describes `command_buffers[i]`; a caller that pushed
/// buffers without matching diagnostics is a bug, not something this
/// function can detect -- see [`execute_plan_with_placements`]'s chunk
/// loop for the one call site that keeps the two vectors in lock-step.
fn check_all_command_buffers(
    command_buffers: &[Retained<ProtocolObject<dyn MTLCommandBuffer>>],
    diagnostics: &[BufferDiagnostics],
) -> Result<(), MetalError> {
    for (command_buffer, buffer_diagnostics) in command_buffers.iter().zip(diagnostics.iter()) {
        check_command_buffer_status(command_buffer, *buffer_diagnostics)?;
    }
    Ok(())
}

/// Public wrapper around `prepare_uniforms_pack::pack_uniforms` (crate-private) --
/// the same packer [`execute`] uses per dispatch, exposed so a caller outside
/// this module (a probe/dump binary) can pack the exact bytes a real
/// dispatch would upload without duplicating the per-`BoundOpKind` match.
pub fn pack_uniforms_for(
    bound: &BoundOp,
    numeric_policy: NumericPolicy,
) -> Result<Vec<u8>, EmitError> {
    prepare_uniforms_pack::pack_uniforms(bound, numeric_policy, &crate::msl::ambient_knobs())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod layout_admission_tests;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod layout_bytes_tests;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod packed_normalized_projection_tests;
#[cfg(all(test, feature = "metal-tiled-gemm"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod widening_decode_parity_tests;
#[cfg(all(test, feature = "metal-output-placement", feature = "metal-plan-stable-buffers"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod refit_rows_tests;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod bind_and_lower_tests;
#[cfg(test)]
mod command_buffer_failed_label_tests {
    use super::label_or_unlabeled;

    #[test]
    fn nil_label_becomes_unlabeled_marker() {
        assert_eq!(label_or_unlabeled(None), "<unlabeled>");
    }

    #[test]
    fn present_label_is_kept_verbatim() {
        assert_eq!(
            label_or_unlabeled(Some("decode_layer_17")),
            "decode_layer_17"
        );
    }

    #[test]
    fn empty_label_is_kept_not_replaced() {
        assert_eq!(label_or_unlabeled(Some("")), "");
    }
}
#[cfg(all(test, feature = "metal-tiled-gemm"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod layout_rule_tests;
