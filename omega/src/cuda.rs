//! CUDA C kernel emission — the third ISA target over the same [`BoundOp`]
//! descriptor [`crate::msl::emit`] (Metal) and [`crate::wgsl::emit_wgsl`]
//! (WGSL) already emit from. Same "runtime uniforms, not baked constants"
//! stance, same per-[`Keep`] execution model, same structural cacheability
//! property (`same_structure_different_extents_yield_identical_source`
//! below) — this module differs only in target ISA (`extern "C" __global__`
//! CUDA C instead of MSL/WGSL text) and, for now, in which of
//! [`crate::msl`]'s optimized fast paths it ports: this crate's row-blocked
//! and tiled-`simdgroup_matrix` GEMM paths are Metal-`simdgroup`-specific and
//! have no port here yet, so every op renders through the generic per-thread
//! (elementwise/scan) or per-output-element (reduce) path.
//!
//! # Emitter and driver boundary
//!
//! This module is pure string generation over an already-bound [`BoundOp`] —
//! it never links `libcuda`, `nvrtc`, or any NVIDIA driver, and has zero
//! dependencies (`cuda = []` in `Cargo.toml`). That is what lets it build and
//! its tests run on a machine with no NVIDIA GPU, including the macOS CI host
//! that gates this crate. The emitted CUDA C source is never compiled here
//! (`nvcc`/`nvrtc` are not invoked by this module), so this module's tests
//! prove emission STRUCTURE only — that the right buffers, unpack calls, and
//! control flow appear in the text — not numeric execution parity. The
//! separately gated `cuda-driver` module uses cudarc and NVRTC to compile and
//! launch the supported emitted graph subset. This module remains the source
//! EMITTER; `crate::backend::GpuDriver::Cuda` exists only when that driver
//! feature is enabled (see `crate::backend`'s own doc, §B.4 of the
//! 2026-09-04 design).
//!
//! # v1 scope
//!
//! - **Elementwise**, **`Keep::Reduce`** (serial per-output-element fold, plus
//!   a warp-shuffle cooperative fold for the associative/commutative
//!   `ScalarOp`s — see `reduce_is_cooperative`), and **`Keep::Scan`**
//!   (one thread, serial over every outer line — matching
//!   `proxima_tensor::cpu::run_scan`'s persistent accumulator, the same shape
//!   `crate::wgsl::render_scan` takes).
//! - **Gather.** A fault buffer records an out-of-range fetched index (the
//!   `atomicOr`-based flag `push_gather_fetch` emits) the same way
//!   `crate::msl`'s own gather-fetch renderer's `atomic_fetch_max` does, so
//!   `omega::execute`'s driver can turn a nonzero slot into the same
//!   `TensorError::GatherIndexOutOfRange` the CPU oracle reports.
//! - **Packed operands**: `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q4_0`/`Q5_0` plus
//!   `Float16`/`BFloat16`, ported from [`crate::msl`]'s own unpack constants
//!   — see [`Q4K_UNPACK_CUDA`] and its siblings.
//! - **`f32`/`f16`** (`type_token`) — `f16` needs `<cuda_fp16.h>`'s
//!   `__half`, this module's one CUDA-specific preamble line MSL's `half`
//!   needed no analogue for.
//!
//! # Not in v1
//!
//! - **`Iota`/`Constant`** — [`EmitError::CudaUnsupportedOpKind`], the same
//!   v1 boundary [`crate::wgsl`] draws.
//! - **The row-blocked packed-matmul and tiled `simdgroup_matrix` GEMM fast
//!   paths** `crate::msl` carries — Metal-`simdgroup`-specific amortizations
//!   with no CUDA `wmma`/tensor-core port here yet. Every packed op renders
//!   through the generic per-element unpack accessor instead.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use proxima_numeric::block_layout::BlockLayout;
use proxima_numeric::{DType, FloatLayout, NumericPolicy, NumericRewrite, ScaleArithmetic, admit};
use proxima_tensor::{
    ActivationLimits, BoundOp, BoundOpKind, ComposedBody, DeviceMemory, Executes, Form, Keep,
    Layout, Lookup, NodeId, Op, ReduceInit, Refusal, ScalarOp, ScorePlanes, StepArg,
};

use crate::backend::cuda::dialect::Cuda;
use crate::cuda_cached_attention::{
    cached_attention_entry_name, cached_attention_runtime_bounds, render_cached_attention_cuda,
};
use crate::cuda_cached_attention_tiled::{ATTENTION_TILE_MIN_ROWS, cached_attention_tile_rows};
use crate::epilogue::{
    broadcast_reduce_takes_block, epilogue_operand_is_loop_invariant, index32_reach_fits,
    reduce_block_width,
};
use crate::error::EmitError;
use crate::grid::checked_product;
use crate::identity::{op_token, operand_codecs, reduce_epilogue_is_identity};
use crate::lowering::{
    Binding, Codec, OperandDtypes, PackedOperands, dispatch_bindings, gather_count,
    gather_is_reduction_invariant, gather_slots, is_cooperative_reduce_op, operand_dtype,
    program_operand_dtypes, reduction_dims,
};
use crate::render::HardwareScalar;
use target::Target;

mod block_dot;
mod block_quantize;
mod grouped_gemm;
mod int8_gemm;
pub(crate) mod mma_gemm;
mod plane_dot;
mod radix_dot;
mod row_tile;
mod split_attention;
mod staged_matvec;
mod sub_block_dot;
pub mod target;
pub use block_quantize::Missing;
#[cfg(any(test, feature = "cuda-driver"))]
use block_quantize::block_quantize_groups;
use block_quantize::{block_quantize_grid, quantize_device, render_block_quantize};
#[cfg(feature = "cuda-driver")]
pub(crate) use block_quantize::{consumer_missing, producer_missing};
use grouped_gemm::{
    GroupedGemm, compaction_buffer_words, grouped_entry, grouped_gemm_plan, pair, prepass_entry,
    prepass_source,
};
use int8_gemm::INT8_MMA_INSTRUCTION;
pub use int8_gemm::is_int8_weight;
pub use mma_gemm::is_mma_weight;
use mma_gemm::{
    GEMM_THREADS, MMA_F16_HELPER, MMA_GEMM_HELPERS, MMA_INSTRUCTION, mma_contraction_grant,
    mma_gemm_plan, mma_gemm_threads, push_mma_gemm_body, reads_prequantized_activation,
};
use row_tile::{ROW_TILE, push_row_tiled_cooperative_body, row_tile_axis};
use split_attention::{
    render_combine, split_chunks, split_pass, split_scratch_len, split_scratch_node,
};
use staged_matvec::{
    STAGED_THREADS, push_staged_matvec_body, staged_matvec_plan, staged_matvec_threads,
    staged_prepass, staged_prepass_grid, staged_scratch_len, staged_scratch_node,
};

/// Appended to a Q4_0 matvec's CUDA entry name only when
/// `NumericPolicy::activation_quantization` is granted and the dp4a
/// recogniser matches -- the int8-activation body is a different kernel from
/// the f32 body for the same op, so the two must never share a compiled
/// module.
const ACTIVATION_QUANTIZED_MATVEC_TOKEN: &str = "_aq8dp4";

/// Every lane of one NVIDIA warp — fixed at 32 on every CUDA-capable GPU
/// generation to date, the same "hardware-family fact, never a policy knob"
/// class `crate::sized::SIMD_WIDTH` is in for Apple's SIMD-group (restated
/// rather than shared: the two are numerically equal but are DIFFERENT
/// hardware facts about different vendors' GPUs, and conflating them would
/// make a change to one silently affect the other). Not read from a device
/// at emit time — emission has no device handle, only the [`BoundOp`]'s
/// structure — so this has to be the compile-time constant a driver's
/// dispatch is built to honor unconditionally.
pub const WARP_SIZE: u64 = 32;

/// One compiled CUDA kernel: source text, its `extern "C"` entry point, the
/// buffer-index -> data mapping a driver needs to bind before launch (the
/// same [`Binding`] list [`crate::msl::emit`]/[`crate::wgsl::emit_wgsl`]
/// return), and the launch geometry this dispatch needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaKernel {
    pub source: String,
    pub entry: String,
    pub bindings: Vec<Binding>,
    pub grid: CudaGridSpec,
    /// Arena buffers a driver binds after the [`Binding::Uniforms`] slot, in
    /// kernel-argument order, each with its element count. Non-empty only for
    /// a kind that writes outputs beyond [`Binding::Output`] (`MoeTopK`); the
    /// list is `BoundOpKind::moe_topk_extra_outputs`, the one layout the CPU
    /// interpreter's extra sink and the Metal backend follow too.
    pub extra_outputs: Vec<(NodeId, usize)>,
    /// Kernels the driver launches, in order, on the same stream before this one.
    /// Empty for every kernel `emit_cuda_with_policy` produces today.
    pub prologue: Vec<CudaKernel>,
    /// Words of the route-compaction buffer the driver binds after this kernel's own bindings
    /// (and after the prologue's own, which names the same buffer); zero when the kernel takes none.
    pub route_compaction_words: usize,
    /// The reduce body `render_reduce` chose for this kernel, named by the branch that chose it
    /// (`"mma-gemm"`, `"staged-matvec"`, `"cooperative-reduce"`, ...); empty for a kernel that is not a
    /// `Keep::Reduce` fold. Per-op timing reads it so a row names the kernel that ran, not the op kind.
    pub reduce_path: &'static str,
}

pub(crate) use crate::grid::MAX_GRID_BLOCKS;
pub use crate::grid::{DEFAULT_BLOCK_WIDTH, LaunchGrid as CudaGridSpec};

/// Emits a CUDA C kernel from a bound [`BoundOp`] — the CUDA counterpart of
/// [`crate::msl::emit`]. See the module doc for exactly which op shapes v1
/// covers.
///
/// # Errors
/// [`EmitError::UnsupportedDType`] for anything but `Float32`/`Float16`,
/// [`EmitError::CudaUnsupportedOpKind`] for `CachedAttention`,
/// [`EmitError::ArityMismatch`]/[`EmitError::ReductionBodyIsSelect`]/
/// [`EmitError::EmptyScan`] for the same structural failures
/// [`crate::msl::emit`] rejects.
///
/// # Examples
///
/// ```
/// use proxima_numeric::DType;
/// use proxima_tensor::{Extent, IndexMap, Op, ScalarOp, append, map};
///
/// let mut program = Vec::new();
/// let source = append(
///     &mut program,
///     Op::Input {
///         dtype: DType::FLOAT32,
///         shape: vec![Extent::Static(4)],
///         name: None,
///     },
/// );
/// let activated = append(
///     &mut program,
///     Op::Elementwise {
///         dtype: DType::FLOAT32,
///         body: ScalarOp::Tanh,
///         operands: vec![(source, IndexMap::Affine(map::projection(1, &[0])))],
///         name: None,
///     },
/// );
///
/// let shapes = proxima_tensor::infer(&program, &[])?;
/// // `bind` binds only what `outputs` reaches (`bind_plain`'s reachability
/// // pass, ROW 541, `proxima-tensor/docs/discipline.md`) -- an empty
/// // outputs list binds nothing.
/// let bound_ops = proxima_tensor::bind(
///     &program,
///     &shapes,
///     &[activated],
///     proxima_numeric::NumericPolicy::default(),
/// )?;
/// let packed_operands = omega::PackedOperands::new();
/// let kernel = omega::emit_cuda(&bound_ops[0], &packed_operands)?;
/// assert!(kernel.source.contains("extern \"C\" __global__"));
/// assert!(kernel.source.contains("tanhf("));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn emit_cuda(
    resolved: &BoundOp,
    packed_operands: &PackedOperands,
) -> Result<CudaKernel, EmitError> {
    emit_cuda_with_policy(resolved, packed_operands, NumericPolicy::default())
}

/// Device facts that shape emitted launch grids; the default is an unknown device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EmitDevice {
    pub multiprocessors: u32,
}

/// [`emit_cuda_with_operand_dtypes`] for an op bound from `program`: the operand-dtype table is
/// built from the program by [`program_operand_dtypes`], the one table every emitter reads, so an
/// elementwise operand of another dtype than the op's own is converted on read.
///
/// # Errors
/// Whatever [`emit_cuda_with_operand_dtypes`] returns.
pub fn emit_cuda_for_program(
    program: &[Op],
    resolved: &BoundOp,
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
) -> Result<CudaKernel, EmitError> {
    let table = program_operand_dtypes(
        program,
        core::slice::from_ref(resolved),
        packed_operands,
        numeric_policy,
        &executes(&Target::CUDA),
    );
    emit_cuda_with_operand_dtypes(
        resolved,
        packed_operands,
        numeric_policy,
        EmitDevice::default(),
        &table,
    )
}

pub fn emit_cuda_with_policy(
    resolved: &BoundOp,
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
) -> Result<CudaKernel, EmitError> {
    emit_cuda_on_device(
        resolved,
        packed_operands,
        numeric_policy,
        EmitDevice::default(),
    )
}

/// Emits for a known device: launch grids are shaped to its multiprocessor count.
pub fn emit_cuda_on_device(
    resolved: &BoundOp,
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
) -> Result<CudaKernel, EmitError> {
    emit_cuda_with_operand_dtypes(
        resolved,
        packed_operands,
        numeric_policy,
        device,
        &OperandDtypes::new(),
    )
}

/// [`emit_cuda_on_device`] reading each elementwise operand in the dtype `operand_dtypes` records
/// for its producing node (the shared [`OperandDtypes`] table Metal reads too); an absent node
/// reads in the op's own dtype.
pub fn emit_cuda_with_operand_dtypes(
    resolved: &BoundOp,
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
    operand_dtypes: &OperandDtypes,
) -> Result<CudaKernel, EmitError> {
    emit_on_target(
        Target::CUDA,
        resolved,
        packed_operands,
        numeric_policy,
        device,
        operand_dtypes,
    )
}

/// [`emit_cuda_with_operand_dtypes`] for an explicit [`Target`] — the one renderer both
/// card-C dialects go through. Every ISA and warp-width decision below reads
/// `target`; nothing in the emitted text is CUDA-specific by assumption.
pub(crate) fn emit_on_target(
    target: Target,
    resolved: &BoundOp,
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
    operand_dtypes: &OperandDtypes,
) -> Result<CudaKernel, EmitError> {
    validate(resolved)?;
    if let Some(grouped) =
        grouped_kernel(target, resolved, packed_operands, numeric_policy, device, operand_dtypes)?
    {
        return Ok(grouped);
    }
    let quantized = operand_codecs(resolved, packed_operands);
    reject_unserved_prequantized(target, resolved, &quantized, numeric_policy, device)?;
    let form_refusal = executes(&target).admit(resolved).err().map(refusal_kind);
    let attention_chunks = if target.card_asm {
        split_chunks(&resolved.kind, device)
    } else {
        None
    };
    let entry = match cuda_cached_attention_class(&resolved.kind) {
        Some(class) if target.card_asm => cached_attention_entry_name(
            resolved,
            class,
            attention_chunks,
            numeric_policy,
            &quantized,
        )?,
        _ => entry_name(
            target,
            resolved,
            packed_operands,
            &quantized,
            numeric_policy,
            device,
        ),
    };
    let operand_types = plain_operand_types(target, resolved, &quantized, operand_dtypes)?;
    let entry = format!(
        "{entry}{}",
        operand_type_suffix(target, resolved, &quantized, &operand_types)?
    );
    let mut reduce_path = "";
    let source = match &resolved.kind {
        BoundOpKind::Elementwise { .. } => {
            render_elementwise(target, resolved, &entry, &quantized, &operand_types)?
        }
        BoundOpKind::Reduce {
            keep: Keep::Reduce, ..
        } => {
            let (rendered, path) = render_reduce(
                target,
                resolved,
                &entry,
                &quantized,
                numeric_policy,
                device,
                None,
                &operand_types,
            )?;
            reduce_path = path;
            rendered
        }
        BoundOpKind::Reduce {
            keep: Keep::Scan, ..
        } => render_scan(target, resolved, &entry, &quantized)?,
        BoundOpKind::Iota => render_leaf(target, resolved, &entry, None)?,
        BoundOpKind::Constant { value } => render_leaf(target, resolved, &entry, Some(*value))?,
        // no CUDA or HIP kernel draws the sink term; rendering the op without it would normalize
        // every head by the wrong denominator
        BoundOpKind::CachedAttention {
            attention_sink: true,
            ..
        } => {
            return Err(EmitError::CudaUnsupportedOpKind {
                node: resolved.node,
                kind: "cached_attention_sink",
            });
        }
        // the cached-attention bodies hardwire a 32-lane sub-warp
        // (`threadIdx.x & 31u`, four warps per block, a 16-step shuffle tree),
        // so `executes` grants the form only to a target whose wavefront that describes.
        _ if form_refusal.is_some() => {
            return Err(EmitError::CudaUnsupportedOpKind {
                node: resolved.node,
                kind: form_refusal.unwrap_or(UNGRANTED_FORM_KIND),
            });
        }
        BoundOpKind::CachedAttention { .. } => match attention_chunks {
            Some(chunks) => render_combine(resolved, &entry, chunks, &quantized)?,
            None => render_cached_attention_cuda(resolved, &entry, numeric_policy, &quantized)?,
        },
        BoundOpKind::MoeTopK { .. } => render_moe_topk(target, resolved, &entry)?,
        BoundOpKind::BlockQuantize { .. } => render_block_quantize(target, resolved, &entry)?,
        BoundOpKind::GatedDeltaNet { .. }
        | BoundOpKind::TopFractionSelect { .. }
        | BoundOpKind::RoundBatchedReduce { .. }
        | BoundOpKind::CachedSoftmaxWeights { .. }
        | BoundOpKind::ElementwiseTwin { .. } => {
            return Err(EmitError::CudaUnsupportedOpKind {
                node: resolved.node,
                kind: form_refusal.unwrap_or(UNGRANTED_FORM_KIND),
            });
        }
    };
    let (grid, extra_outputs) =
        extent_fields(target, resolved, &quantized, numeric_policy, device)?;
    let prologue = prologue_kernels(
        target,
        resolved,
        &quantized,
        numeric_policy,
        device,
        &entry,
        &source,
    )?;
    Ok(CudaKernel {
        source,
        entry,
        bindings: dispatch_bindings(resolved),
        grid,
        extra_outputs,
        prologue,
        route_compaction_words: 0,
        reduce_path,
    })
}

/// The grouped kernel with its route prepass as the one prologue kernel, when this target grants
/// [`Form::GroupedContraction`] and the op takes it: the shape the driver launches.
fn grouped_kernel(
    target: Target,
    resolved: &BoundOp,
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
    operand_dtypes: &OperandDtypes,
) -> Result<Option<CudaKernel>, EmitError> {
    if !executes(&target).forms.contains(Form::GroupedContraction) {
        return Ok(None);
    }
    let Some(([prepass, mut grouped], words)) =
        emit_grouped_on_target(target, resolved, packed_operands, numeric_policy, device, operand_dtypes)?
    else {
        return Ok(None);
    };
    grouped.prologue = vec![prepass];
    grouped.route_compaction_words = words;
    Ok(Some(grouped))
}

/// The route prepass and the grouped tensor-core kernel of an expert-grouped contraction on a known
/// device, with the words of the route-compaction buffer to bind after the kernels' own bindings.
/// `None` when the op does not take the form. [`emit_cuda_on_device`] returns the same pair as one
/// kernel whose prologue is the prepass, so the driver launches it through [`CudaKernel::prologue`].
///
/// # Errors
/// Whatever rendering the grouped kernel returns.
pub fn emit_cuda_grouped_on_device(
    resolved: &BoundOp,
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
) -> Result<Option<([CudaKernel; 2], usize)>, EmitError> {
    emit_grouped_on_target(
        Target::CUDA,
        resolved,
        packed_operands,
        numeric_policy,
        device,
        &OperandDtypes::new(),
    )
}

/// The two kernels of the expert-grouped contraction form, and the words of the route-compaction
/// buffer the host binds after the kernels' own bindings: the route prepass first, then the grouped
/// tensor-core kernel launched at the worst-case tile count. `None` for an op that does not take the form.
///
/// # Errors
/// Whatever rendering the grouped kernel returns.
pub(crate) fn emit_grouped_on_target(
    target: Target,
    resolved: &BoundOp,
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
    operand_dtypes: &OperandDtypes,
) -> Result<Option<([CudaKernel; 2], usize)>, EmitError> {
    if !target.card_asm || !resolved.launches() {
        return Ok(None);
    }
    validate(resolved)?;
    let quantized = operand_codecs(resolved, packed_operands);
    let input = crate::bind_plan::routed_contraction_input(
        resolved, packed_operands, operand_dtypes, numeric_policy,
    );
    let Some(plan) = grouped_gemm_plan(resolved, &quantized, numeric_policy) else {
        return Ok(None);
    };
    if let Some((_, input)) = input {
        // CUDA grouped kernels read f32 storage. Both floating MMA components then
        // stage through half, and the split cannot recover an overflowing high part.
        let storage = device_scalar(DType::Layout(input.source()));
        let staged = target.mma_operand_codec().and_then(|codec| codec.to_dtype());
        let staging_admitted = matches!(staged, Some(DType::Layout(layout)) if input.accepts(layout));
        if !storage.is_some_and(|scalar| scalar.class == DeviceClass::Word)
            || (plan.gemm.int8.is_none() && !staging_admitted)
        {
            return Ok(None);
        }
    } else if !packed_operands.contains_key(&resolved.operands()[plan.gemm.activation].0) {
        return Ok(None);
    }
    let base = entry_name(
        target,
        resolved,
        packed_operands,
        &quantized,
        numeric_policy,
        device,
    );
    let entry = grouped_entry(&base);
    let (mut source, reduce_path) = render_reduce(
        target,
        resolved,
        &entry,
        &quantized,
        numeric_policy,
        device,
        Some(&plan),
        &[],
    )?;
    let prepass = prepass_entry(&entry);
    source.push_str(&prepass_source(
        resolved,
        &plan,
        &prepass,
        type_token(target, resolved.node, resolved.dtype)?,
    )?);
    let [prepass_kernel, mut gemm_kernel] = pair(
        source,
        [prepass, entry],
        resolved,
        &plan,
        dispatch_bindings(resolved),
    )?;
    gemm_kernel.reduce_path = reduce_path;
    Ok(Some((
        [prepass_kernel, gemm_kernel],
        compaction_buffer_words(&plan),
    )))
}

/// A pre-quantized activation is readable only by the int8 gemm and the external-activation staged
/// matvec; any other consumer would read its bytes as floats, so it fails here instead of emitting a wrong kernel.
fn reject_unserved_prequantized(
    target: Target,
    resolved: &BoundOp,
    quantized: &[Option<Codec>],
    numeric_policy: NumericPolicy,
    device: EmitDevice,
) -> Result<(), EmitError> {
    let staged = target.card_asm
        && staged_matvec_plan(target, resolved, quantized, numeric_policy, device)
            .is_some_and(|plan| plan.external.is_some());
    let served = staged
        || (target.card_asm
            && mma_gemm_plan(resolved, quantized, numeric_policy)
                .is_some_and(|plan| plan.int8.is_some()));
    if reads_prequantized_activation(quantized) && !served {
        return Err(EmitError::CudaUnsupportedOpKind {
            node: resolved.node,
            kind: "block_quantize_consumer",
        });
    }
    Ok(())
}

/// The kernels launched ahead of the op: they are sized by its extents like the grid, so a
/// reused kernel rebuilds them rather than keeping the previous extents' launch.
fn prologue_kernels(
    target: Target,
    resolved: &BoundOp,
    quantized: &[Option<Codec>],
    numeric_policy: NumericPolicy,
    device: EmitDevice,
    entry: &str,
    source: &str,
) -> Result<Vec<CudaKernel>, EmitError> {
    if !target.card_asm || !resolved.launches() {
        return Ok(Vec::new());
    }
    match (
        staged_matvec_plan(target, resolved, quantized, numeric_policy, device),
        split_chunks(&resolved.kind, device),
    ) {
        (Some(plan), _) if plan.scratch => {
            Ok(vec![staged_prepass(resolved, &plan, entry, source)?])
        }
        (_, Some(chunks)) => Ok(vec![split_pass(resolved, entry, chunks, quantized)?]),
        _ => Ok(Vec::new()),
    }
}

/// The `CudaKernel` fields that follow the op's extents rather than its text:
/// the launch grid and the extra output buffers. Shared by a fresh emit and by
/// a reused kernel, so a reused kernel carries exactly what a fresh one would.
fn extent_fields(
    target: Target,
    resolved: &BoundOp,
    quantized: &[Option<Codec>],
    numeric_policy: NumericPolicy,
    device: EmitDevice,
) -> Result<(CudaGridSpec, Vec<(NodeId, usize)>), EmitError> {
    // the bound-op layer owns whether an op dispatches at all; an empty tensor
    // is an idle grid here, never a zero-thread launch the driver would reject
    if !resolved.launches() {
        return Ok((CudaGridSpec::idle(), Vec::new()));
    }
    if matches!(resolved.kind, BoundOpKind::BlockQuantize { .. }) {
        return Ok((block_quantize_grid(resolved)?, Vec::new()));
    }
    let cooperative = reduce_is_cooperative(resolved, quantized, numeric_policy);
    let row_tile = target
        .card_asm
        .then(|| row_tile_axis(resolved, quantized, numeric_policy))
        .flatten();
    let gemm = target
        .card_asm
        .then(|| mma_gemm_plan(resolved, quantized, numeric_policy))
        .flatten();
    let reduce_width = cooperative_width(target, resolved, quantized);
    let staged = target
        .card_asm
        .then(|| staged_matvec_plan(target, resolved, quantized, numeric_policy, device))
        .flatten();
    let kind = resolved.kind.name();
    let grid = if let Some(plan) = staged.as_ref() {
        CudaGridSpec::launch(
            resolved.node,
            staged_matvec_threads(resolved, plan),
            Some(STAGED_THREADS),
            kind,
        )?
    } else if let Some(plan) = gemm {
        CudaGridSpec::launch(
            resolved.node,
            mma_gemm_threads(resolved, &plan),
            Some(GEMM_THREADS),
            kind,
        )?
    } else {
        CudaGridSpec::launch(
            resolved.node,
            grid_threads(
                target,
                resolved,
                numeric_policy,
                cooperative,
                cooperative && lane_major_reduce(resolved, quantized),
                row_tile,
                reduce_width,
            )?,
            match &resolved.kind {
                BoundOpKind::MoeTopK { expert_count, .. } => {
                    Some(moe_block_width(target, *expert_count))
                }
                BoundOpKind::CachedAttention { .. } => Some(attention_block_width(target)),
                _ => cooperative.then_some(reduce_width),
            },
            kind,
        )?
    };
    if grid.blocks() > MAX_GRID_BLOCKS {
        return Err(EmitError::GridExceedsThreadIndex {
            node: resolved.node,
            threads: grid.threads(),
            limit: MAX_GRID_BLOCKS * grid.block_width_or_default(),
        });
    }
    let mut extra_outputs = resolved
        .kind
        .moe_topk_extra_outputs(resolved.extents.iter().product::<u64>() as usize);
    if let Some(plan) = staged.as_ref().filter(|plan| plan.scratch) {
        extra_outputs.push((
            staged_scratch_node(resolved.node),
            staged_scratch_len(plan.reduction),
        ));
    }
    if let Some(chunks) = split_chunks(&resolved.kind, device) {
        extra_outputs.push((
            split_scratch_node(resolved.node),
            split_scratch_len(&resolved.kind, chunks),
        ));
    }
    Ok((grid, extra_outputs))
}

/// one warp lane per element, so a block is exactly one warp wide.
const Q8_1_BLOCK_ELEMENTS: u64 = 32;

const Q8_1_QUANTIZE_ENTRY: &str = "omega_cuda_q8_1_quantize";

const Q8_1_QUANTIZE_ENTRY_TEXT: &str = r#"
extern "C" __global__ void omega_cuda_q8_1_quantize(const float *in, float *out, const long long *u) {
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long block = gid / 32;
    const bool live = block < u[0];
    omega_q8_1_quantize_block(in, out, live ? block : u[0] - 1, (unsigned int)(gid & 31), live);
}
"#;

/// The activation quantize that feeds a dp4a matvec body (S3): one warp per
/// 32-element block, written as `block_q8_1` bytes into `scratch`. Emitted but
/// not yet called from `emit_cuda_with_policy`; the driver launches it through
/// [`CudaKernel::prologue`].
pub fn emit_q8_1_quantize(
    activation: NodeId,
    scratch: NodeId,
    element_count: u64,
) -> Result<CudaKernel, EmitError> {
    if element_count == 0 || !element_count.is_multiple_of(Q8_1_BLOCK_ELEMENTS) {
        return Err(EmitError::CudaUnsupportedOpKind {
            node: activation,
            kind: "q8_1_quantize_length_not_block_multiple",
        });
    }
    let block_count = element_count / Q8_1_BLOCK_ELEMENTS;
    let grid = CudaGridSpec::launch(
        activation,
        checked_product(activation, [block_count, WARP_SIZE])?,
        Some(WARP_SIZE),
        "q8_1_quantize",
    )?;
    if grid.blocks() > MAX_GRID_BLOCKS {
        return Err(EmitError::GridExceedsThreadIndex {
            node: activation,
            threads: grid.threads(),
            limit: MAX_GRID_BLOCKS * grid.block_width_or_default(),
        });
    }
    Ok(CudaKernel {
        source: [
            "#include <cuda_fp16.h>\n",
            &Target::CUDA.lane_mask_define(),
            &quantize_device(&BlockLayout::Q8_1, ScaleArithmetic::Quotient),
            Q8_1_QUANTIZE_ENTRY_TEXT,
        ]
        .concat(),
        entry: String::from(Q8_1_QUANTIZE_ENTRY),
        bindings: vec![
            Binding::Input(activation),
            Binding::Output(scratch),
            Binding::Uniforms,
        ],
        grid,
        extra_outputs: Vec::new(),
        prologue: Vec::new(),
        route_compaction_words: 0,
        reduce_path: "",
    })
}

/// Emits a whole bound program, moving a previous kernel across when the op
/// for the same node has the same text-reaching fields (`dtype` and `kind`).
/// A reused kernel keeps its source, entry and bindings and takes its grid and
/// extra outputs from the new op, so it equals a fresh emit field for field.
/// Returns the kernels in `resolved` order and how many were reused. On a
/// failed emit the error carries the failing op's node, as the cold path does.
///
/// Teaching pointer: [`emit_cuda_with_policy`] takes its text from
/// `(dtype, kind, packed_operands, numeric_policy)`; extents reach the kernel
/// only through the uniforms and the launch grid, which are recomputed here.
/// The caller owns the "same packed operands and policy" half of that premise.
pub fn emit_cuda_reusing(
    previous_bound: &[BoundOp],
    previous_kernels: Vec<CudaKernel>,
    resolved: &[BoundOp],
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
) -> Result<(Vec<CudaKernel>, usize), (NodeId, EmitError)> {
    emit_cuda_reusing_with_operand_dtypes(
        previous_bound,
        previous_kernels,
        resolved,
        packed_operands,
        numeric_policy,
        device,
        &OperandDtypes::new(),
    )
}

/// [`emit_cuda_reusing`] reading operands from the shared [`OperandDtypes`] table; the caller owns
/// the premise that `operand_dtypes` is the same one the previous kernels were emitted under.
pub fn emit_cuda_reusing_with_operand_dtypes(
    previous_bound: &[BoundOp],
    previous_kernels: Vec<CudaKernel>,
    resolved: &[BoundOp],
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
    operand_dtypes: &OperandDtypes,
) -> Result<(Vec<CudaKernel>, usize), (NodeId, EmitError)> {
    emit_reusing_on_target(
        Target::CUDA,
        previous_bound,
        previous_kernels,
        resolved,
        packed_operands,
        numeric_policy,
        device,
        operand_dtypes,
    )
}

#[allow(clippy::too_many_arguments)] // one context per argument; a bundle would be a type that only relocates them
pub(crate) fn emit_reusing_on_target(
    target: Target,
    previous_bound: &[BoundOp],
    previous_kernels: Vec<CudaKernel>,
    resolved: &[BoundOp],
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
    operand_dtypes: &OperandDtypes,
) -> Result<(Vec<CudaKernel>, usize), (NodeId, EmitError)> {
    let mut previous: BTreeMap<NodeId, (&BoundOp, Option<CudaKernel>)> = previous_bound
        .iter()
        .zip(previous_kernels)
        .map(|(bound, kernel)| (bound.node, (bound, Some(kernel))))
        .collect();
    let mut reused = 0;
    let mut kernels = Vec::with_capacity(resolved.len());
    for bound in resolved {
        let unchanged = previous
            .get_mut(&bound.node)
            .filter(|(old, _)| {
                same_emitted_text(target, old, bound, packed_operands, numeric_policy, device)
            })
            .and_then(|(_, kernel)| kernel.take());
        kernels.push(match unchanged {
            Some(kernel) => {
                reused += 1;
                refit_extent_fields(
                    target,
                    kernel,
                    bound,
                    packed_operands,
                    numeric_policy,
                    device,
                    operand_dtypes,
                )
                .map_err(|error| (bound.node, error))?
            }
            None => emit_on_target(
                target,
                bound,
                packed_operands,
                numeric_policy,
                device,
                operand_dtypes,
            )
            .map_err(|error| (bound.node, error))?,
        });
    }
    Ok((kernels, reused))
}

/// Moves one kernel from `old` to `new` in place: the text is kept when the two
/// ops emit the same CUDA C, and the grid always follows `new`'s extents.
/// Returns whether the text was kept.
///
/// # Errors
/// The emit error of `new` when the text has to be regenerated.
pub fn refit_kernel(
    old: &BoundOp,
    new: &BoundOp,
    kernel: &mut CudaKernel,
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
) -> Result<bool, EmitError> {
    refit_kernel_with_operand_dtypes(
        old,
        new,
        kernel,
        packed_operands,
        numeric_policy,
        device,
        &OperandDtypes::new(),
    )
}

/// [`refit_kernel`] regenerating from the shared [`OperandDtypes`] table when the text changed.
///
/// # Errors
/// The emit error of `new` when the text has to be regenerated.
pub fn refit_kernel_with_operand_dtypes(
    old: &BoundOp,
    new: &BoundOp,
    kernel: &mut CudaKernel,
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
    operand_dtypes: &OperandDtypes,
) -> Result<bool, EmitError> {
    refit_kernel_on_target(
        Target::CUDA,
        old,
        new,
        kernel,
        packed_operands,
        numeric_policy,
        device,
        operand_dtypes,
    )
}

#[allow(clippy::too_many_arguments)] // one context per argument; a bundle would be a type that only relocates them
pub(crate) fn refit_kernel_on_target(
    target: Target,
    old: &BoundOp,
    new: &BoundOp,
    kernel: &mut CudaKernel,
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
    operand_dtypes: &OperandDtypes,
) -> Result<bool, EmitError> {
    if !same_emitted_text(target, old, new, packed_operands, numeric_policy, device) {
        *kernel = emit_on_target(
            target,
            new,
            packed_operands,
            numeric_policy,
            device,
            operand_dtypes,
        )?;
        return Ok(false);
    }
    refit_extent_fields_in_place(target, kernel, new, packed_operands, numeric_policy, device, operand_dtypes)?;
    Ok(true)
}

/// [`refit_kernel`] for an op already known to emit the same text: only the launch grid,
/// extra outputs and prologue follow `new`'s extents.
///
/// # Errors
/// The emit error of `new` when its grid cannot be derived.
pub fn refit_grid(
    kernel: &mut CudaKernel,
    new: &BoundOp,
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
) -> Result<(), EmitError> {
    refit_grid_on_target(
        Target::CUDA,
        kernel,
        new,
        packed_operands,
        numeric_policy,
        device,
        &OperandDtypes::new(),
    )
}

pub(crate) fn refit_grid_on_target(
    target: Target,
    kernel: &mut CudaKernel,
    new: &BoundOp,
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
    operand_dtypes: &OperandDtypes,
) -> Result<(), EmitError> {
    if let Some(grouped) = grouped_kernel(target, new, packed_operands, numeric_policy, device, operand_dtypes)? {
        *kernel = grouped;
        return Ok(());
    }
    let quantized = operand_codecs(new, packed_operands);
    let staged = target
        .card_asm
        .then(|| {
            new.launches()
                .then(|| staged_matvec_plan(target, new, &quantized, numeric_policy, device))
                .flatten()
        })
        .flatten()
        .filter(|plan| plan.scratch);
    match (staged, kernel.prologue.as_mut_slice()) {
        (Some(plan), [prepass]) => {
            let (grid, extra_outputs) =
                extent_fields(target, new, &quantized, numeric_policy, device)?;
            prepass.grid = staged_prepass_grid(&plan, new.node)?;
            kernel.grid = grid;
            kernel.extra_outputs = extra_outputs;
            Ok(())
        }
        _ => refit_extent_fields_in_place(
            target,
            kernel,
            new,
            packed_operands,
            numeric_policy,
            device,
            operand_dtypes,
        ),
    }
}

/// Whether two ops select the same kernel text, ignoring the extents that only reach the
/// text through packed-operand addressing: [`same_emitted_text`] without that clause.
pub fn same_text_modulo_extents(
    old: &BoundOp,
    new: &BoundOp,
    packed: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
) -> bool {
    same_text_modulo_extents_on_target(Target::CUDA, old, new, packed, numeric_policy, device)
}

/// [`same_text_modulo_extents`] for an explicit [`Target`].
pub(crate) fn same_text_modulo_extents_on_target(
    target: Target,
    old: &BoundOp,
    new: &BoundOp,
    packed: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
) -> bool {
    old.dtype == new.dtype
        && project_text_kind(&old.kind) == project_text_kind(&new.kind)
        && same_text_plan(target, old, new, packed, numeric_policy, device)
}

/// Whether two ops emit the same CUDA C text. Layout stride and base values go
/// to uniforms, so only each stride's zero pattern reaches the text. Extents
/// reach the text only through packed-operand addressing, so an op that reads
/// a packed operand also has to match on extents.
fn same_emitted_text(
    target: Target,
    old: &BoundOp,
    new: &BoundOp,
    packed: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
) -> bool {
    old.dtype == new.dtype
        && project_text_kind(&old.kind) == project_text_kind(&new.kind)
        && (old.extents == new.extents || !(reads_packed(old, packed) || reads_packed(new, packed)))
        && same_text_plan(target, old, new, packed, numeric_policy, device)
}

fn same_text_plan(
    target: Target,
    old: &BoundOp,
    new: &BoundOp,
    packed: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
) -> bool {
    let old_codecs = operand_codecs(old, packed);
    let new_codecs = operand_codecs(new, packed);
    text_plan_token(target, old, &old_codecs, numeric_policy, device)
        == text_plan_token(target, new, &new_codecs, numeric_policy, device)
}

fn reads_packed(resolved: &BoundOp, packed: &PackedOperands) -> bool {
    resolved
        .all_read_sources()
        .any(|(node, _, _)| packed.contains_key(node))
}

/// The kind with every stride and base value replaced by its text-relevant
/// shape, so two kinds that differ only in those values compare equal.
fn project_text_kind(kind: &BoundOpKind) -> BoundOpKind {
    let mut projected = kind.clone();
    match &mut projected {
        BoundOpKind::CachedAttention {
            operands,
            query_rows,
            cached_key_rows,
            new_key_rows,
            new_upper_inclusive,
            cached_lower_inclusive,
            ..
        } => {
            project_operands(operands);
            if cuda_cached_attention_class(kind) == Some(CudaAttentionClass::CachedBound) {
                *cached_key_rows = 1;
            }
            if cached_attention_runtime_bounds(kind) {
                *query_rows = (*query_rows).min(ATTENTION_TILE_MIN_ROWS);
                *new_key_rows = 0;
                *new_upper_inclusive = 0;
                *cached_lower_inclusive = 0;
            }
        }
        BoundOpKind::GatedDeltaNet { operands, .. }
        | BoundOpKind::MoeTopK { operands, .. }
        | BoundOpKind::TopFractionSelect { operands, .. }
        | BoundOpKind::Elementwise { operands, .. }
        | BoundOpKind::ElementwiseTwin { operands, .. }
        | BoundOpKind::CachedSoftmaxWeights { operands, .. }
        | BoundOpKind::BlockQuantize { operands, .. } => project_operands(operands),
        BoundOpKind::Reduce {
            operands,
            out_layout,
            out_scatter,
            epilogue_operands,
            ..
        }
        | BoundOpKind::RoundBatchedReduce {
            operands,
            out_layout,
            out_scatter,
            epilogue_operands,
            ..
        } => {
            project_operands(operands);
            project_operands(epilogue_operands);
            *out_layout = text_layout(out_layout);
            if let Some(lookup) = out_scatter {
                *lookup = text_lookup(lookup);
            }
        }
        BoundOpKind::Iota | BoundOpKind::Constant { .. } => {}
    }
    projected
}

fn project_operands(operands: &mut [(NodeId, Layout, Option<Lookup>)]) {
    for (_, layout, gather) in operands {
        *layout = text_layout(layout);
        if let Some(lookup) = gather {
            *lookup = text_lookup(lookup);
        }
    }
}

fn text_layout(layout: &Layout) -> Layout {
    Layout {
        base: 0,
        strides: layout
            .strides
            .iter()
            .map(|stride| i64::from(*stride != 0))
            .collect(),
    }
}

fn text_lookup(lookup: &Lookup) -> Lookup {
    Lookup {
        indices: lookup.indices,
        index_layout: text_layout(&lookup.index_layout),
        element_stride: 0,
        extent: 0,
    }
}

fn refit_extent_fields(
    target: Target,
    mut kernel: CudaKernel,
    bound: &BoundOp,
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
    operand_dtypes: &OperandDtypes,
) -> Result<CudaKernel, EmitError> {
    refit_extent_fields_in_place(
        target,
        &mut kernel,
        bound,
        packed_operands,
        numeric_policy,
        device,
        operand_dtypes,
    )?;
    Ok(kernel)
}

fn refit_extent_fields_in_place(
    target: Target,
    kernel: &mut CudaKernel,
    bound: &BoundOp,
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
    operand_dtypes: &OperandDtypes,
) -> Result<(), EmitError> {
    if let Some(grouped) = grouped_kernel(target, bound, packed_operands, numeric_policy, device, operand_dtypes)? {
        *kernel = grouped;
        return Ok(());
    }
    let quantized = operand_codecs(bound, packed_operands);
    let (grid, extra_outputs) = extent_fields(target, bound, &quantized, numeric_policy, device)?;
    let prologue = prologue_kernels(
        target,
        bound,
        &quantized,
        numeric_policy,
        device,
        &kernel.entry,
        &kernel.source,
    )?;
    kernel.grid = grid;
    kernel.extra_outputs = extra_outputs;
    kernel.prologue = prologue;
    Ok(())
}
/// The card-C spelling of [`Target::word`], the layout of every runtime `Uniforms`
/// word and every 64-bit index in emitted card-C, derived from the layout rather
/// than written twice. The host writes `width / 8` bytes per field; the device
/// struct must spell a type of exactly that width.
///
/// `long` is never that type. HIP and CUDA device compilation inherits the host
/// (aux) triple's C data model, so on a 64-bit Windows host the device's `long`
/// is 4 bytes under LLP64 while this word is 8: every field after the first is
/// read four bytes early, extents become zero, offsets wrap, and the mismatch
/// surfaces later as a failed copy after a launch that already ran. `long long`
/// is 8 bytes on every card-C target.
///
/// # Errors
/// [`EmitError::CudaUnsupportedWord`] when the configured name resolves to no
/// signed 64-bit integer layout.
pub(crate) fn word_c(target: &Target) -> Result<&'static str, EmitError> {
    target
        .word_layout()
        .as_ref()
        .and_then(card_c_integer)
        .ok_or(EmitError::CudaUnsupportedWord { name: target.word })
}

/// The bytes the host writes per uniform field on `target`.
#[cfg(any(test, feature = "cuda-driver"))]
fn word_bytes(target: &Target) -> Result<usize, EmitError> {
    target
        .word_layout()
        .map(|layout| layout.width() as usize / 8)
        .ok_or(EmitError::CudaUnsupportedWord { name: target.word })
}

/// The fixed-width card-C spelling of the signed 64-bit integer word. The
/// mapping is deliberately narrow: a caller that needs another width adds the
/// arm with its caller, rather than carrying an untested table. The number
/// still comes from its own [`FloatLayout`], never from a hand-written string.
pub(crate) const fn card_c_integer(layout: &FloatLayout) -> Option<&'static str> {
    if layout.is_integer() && layout.width() == 64 && layout.is_signed_integer() {
        Some("long long")
    } else {
        None
    }
}

/// Packs the runtime ABI for the f32 elementwise CUDA kernels.
///
/// The host and device words are both derived from [`Target::word`], so the two sides
/// cannot drift: every field is `word.width() / 8` bytes on the host and
/// [`word_c`] in the emitted struct. Keeping the packer beside the emitter makes
/// the source layout and the host layout one contract. `cuda_driver::launch`
/// (this crate's own `cuda-driver` feature) is the one non-test caller — the
/// `cuda` feature alone is the dependency-free emitter this module's own doc
/// describes, with no binding/argument packer wired to it yet, so this stays
/// test-only in that build rather than dead code the lint has to be silenced
/// around.
#[cfg(any(test, feature = "cuda-driver"))]
pub(crate) fn pack_elementwise_uniforms(resolved: &BoundOp) -> Result<Vec<u8>, EmitError> {
    if !matches!(resolved.kind, BoundOpKind::Elementwise { .. }) {
        return Err(EmitError::RenderKindMismatch {
            node: resolved.node,
            expected: "elementwise",
            found: resolved.kind.name(),
        });
    }
    let rank_len = resolved.extents.len().max(1);
    let mut bytes = Vec::new();
    push_cuda_i64(&mut bytes, resolved.extents.iter().product::<u64>() as i64);
    for slot in 0..rank_len {
        push_cuda_i64(
            &mut bytes,
            resolved.extents.get(slot).copied().unwrap_or(0) as i64,
        );
    }
    for (_, layout, _) in resolved.operands() {
        push_cuda_i64(&mut bytes, layout.base);
    }
    for (_, layout, _) in resolved.operands() {
        for slot in 0..rank_len {
            push_cuda_i64(&mut bytes, layout.strides.get(slot).copied().unwrap_or(0));
        }
    }
    push_cuda_gather_uniforms(&mut bytes, resolved, rank_len);
    Ok(bytes)
}

#[cfg(any(test, feature = "cuda-driver"))]
fn push_cuda_i64(bytes: &mut Vec<u8>, value: i64) {
    bytes.extend_from_slice(&value.to_ne_bytes());
}

#[cfg(any(test, feature = "cuda-driver"))]
fn push_cuda_i64_row(bytes: &mut Vec<u8>, values: &[i64], width: usize) {
    for slot in 0..width {
        push_cuda_i64(bytes, values.get(slot).copied().unwrap_or(0));
    }
}

#[cfg(any(test, feature = "cuda-driver"))]
fn push_cuda_extents(bytes: &mut Vec<u8>, extents: &[u64], width: usize) {
    for slot in 0..width {
        push_cuda_i64(bytes, extents.get(slot).copied().unwrap_or(0) as i64);
    }
}

#[cfg(any(test, feature = "cuda-driver"))]
fn contiguous_strides(extents: &[u64]) -> Vec<i64> {
    let mut strides = vec![0_i64; extents.len()];
    let mut stride = 1_i64;
    for (index, extent) in extents.iter().enumerate().rev() {
        strides[index] = stride;
        stride = stride.saturating_mul(*extent as i64);
    }
    strides
}

#[cfg(any(test, feature = "cuda-driver"))]
fn push_cuda_gather_uniforms(bytes: &mut Vec<u8>, bound: &BoundOp, rank_len: usize) {
    let gathers: Vec<&Lookup> = bound
        .operands()
        .iter()
        .filter_map(|(_, _, lookup)| lookup.as_ref())
        .collect();
    for lookup in &gathers {
        push_cuda_i64(bytes, lookup.index_layout.base);
    }
    for lookup in &gathers {
        push_cuda_i64_row(bytes, &lookup.index_layout.strides, rank_len);
    }
    for lookup in &gathers {
        push_cuda_i64(bytes, lookup.element_stride);
    }
    for lookup in &gathers {
        push_cuda_i64(bytes, lookup.extent as i64);
    }
}

/// Packs every CUDA/HIP graph ABI currently emitted by this module.
/// The field order mirrors the `Uniforms` declarations in the renderers;
/// every field is [`word_c`], so the host representation is fixed at
/// `word.width() / 8`-byte words. This is the host half of the ABI contract and
/// is available with the `cuda-driver` feature (or in this crate's tests), which
/// is what a conformance benchmark or an external driver calls.
#[cfg(any(test, feature = "cuda-driver"))]
pub fn pack_cuda_uniforms(resolved: &BoundOp) -> Result<Vec<u8>, EmitError> {
    let rank_len = resolved.extents.len().max(1);
    let mut bytes = Vec::new();
    match &resolved.kind {
        BoundOpKind::Elementwise { .. } => return pack_elementwise_uniforms(resolved),
        BoundOpKind::Reduce {
            keep: Keep::Reduce,
            output_axes,
            out_layout,
            epilogue_operands,
            epilogue_broadcast_axes,
            ..
        } => {
            let reduce_axes = reduction_dims(resolved, output_axes);
            let is_broadcast_epilogue = !epilogue_broadcast_axes.is_empty();
            let output_rank_len = if is_broadcast_epilogue {
                rank_len
            } else {
                output_axes.len().max(1)
            };
            let reduce_rank_len = reduce_axes.len().max(1);
            let output_total = if is_broadcast_epilogue {
                resolved.extents.iter().product::<u64>()
            } else {
                output_axes
                    .iter()
                    .map(|axis| resolved.extents[*axis as usize])
                    .product::<u64>()
            };
            push_cuda_i64(&mut bytes, output_total as i64);
            push_cuda_i64(
                &mut bytes,
                reduce_axes
                    .iter()
                    .map(|axis| resolved.extents[*axis as usize])
                    .product::<u64>() as i64,
            );
            let output_extents: Vec<i64> = if is_broadcast_epilogue {
                resolved
                    .extents
                    .iter()
                    .map(|extent| *extent as i64)
                    .collect()
            } else {
                output_axes
                    .iter()
                    .map(|axis| resolved.extents[*axis as usize] as i64)
                    .collect()
            };
            let reduction_extents: Vec<i64> = reduce_axes
                .iter()
                .map(|axis| resolved.extents[*axis as usize] as i64)
                .collect();
            push_cuda_i64_row(&mut bytes, &output_extents, output_rank_len);
            push_cuda_i64_row(&mut bytes, &reduction_extents, reduce_rank_len);
            for (_, layout, _) in resolved.operands() {
                push_cuda_i64(&mut bytes, layout.base);
            }
            for (_, layout, _) in resolved.operands() {
                push_cuda_i64_row(&mut bytes, &layout.strides, rank_len);
            }
            push_cuda_i64(&mut bytes, out_layout.base);
            push_cuda_i64_row(&mut bytes, &out_layout.strides, rank_len);
            if !epilogue_operands.is_empty() {
                for (_, layout, _) in epilogue_operands {
                    push_cuda_i64(&mut bytes, layout.base);
                }
                for (_, layout, _) in epilogue_operands {
                    push_cuda_i64_row(&mut bytes, &layout.strides, output_rank_len);
                }
            }
            if is_broadcast_epilogue {
                push_cuda_i64_row(&mut bytes, &contiguous_strides(&resolved.extents), rank_len);
            }
            push_cuda_gather_uniforms(&mut bytes, resolved, rank_len);
        }
        BoundOpKind::Reduce {
            keep: Keep::Scan,
            out_layout,
            ..
        } => {
            let outer_rank = resolved.extents.len().saturating_sub(1);
            let outer_rank_len = outer_rank.max(1);
            push_cuda_i64(
                &mut bytes,
                resolved.extents[..outer_rank].iter().product::<u64>() as i64,
            );
            push_cuda_i64(
                &mut bytes,
                resolved.extents.last().copied().unwrap_or(1) as i64,
            );
            push_cuda_extents(&mut bytes, &resolved.extents[..outer_rank], outer_rank_len);
            for (_, layout, _) in resolved.operands() {
                push_cuda_i64(&mut bytes, layout.base);
            }
            for (_, layout, _) in resolved.operands() {
                push_cuda_i64_row(&mut bytes, &layout.strides, rank_len);
            }
            push_cuda_i64(&mut bytes, out_layout.base);
            push_cuda_i64_row(&mut bytes, &out_layout.strides, rank_len);
        }
        BoundOpKind::Iota | BoundOpKind::Constant { .. } | BoundOpKind::MoeTopK { .. } => {
            push_cuda_i64(&mut bytes, resolved.extents.iter().product::<u64>() as i64);
        }
        BoundOpKind::BlockQuantize { .. } => {
            push_cuda_i64(&mut bytes, block_quantize_groups(resolved)? as i64);
        }
        BoundOpKind::CachedAttention {
            query_rows,
            kv_heads,
            query_groups,
            new_key_rows,
            new_upper_inclusive,
            cached_lower_inclusive,
            ..
        } => {
            push_cuda_i64(&mut bytes, (query_rows * kv_heads * query_groups) as i64);
            if cached_attention_runtime_bounds(&resolved.kind) {
                push_cuda_i64(&mut bytes, *new_key_rows as i64);
                push_cuda_i64(&mut bytes, *new_upper_inclusive);
                push_cuda_i64(&mut bytes, *cached_lower_inclusive);
            }
        }
        BoundOpKind::GatedDeltaNet { .. }
        | BoundOpKind::TopFractionSelect { .. }
        | BoundOpKind::RoundBatchedReduce { .. }
        | BoundOpKind::CachedSoftmaxWeights { .. }
        | BoundOpKind::ElementwiseTwin { .. } => {
            return Err(EmitError::CudaUnsupportedOpKind {
                node: resolved.node,
                kind: resolved.kind.name(),
            });
        }
    }
    Ok(bytes)
}

/// The `struct Uniforms` body between its braces, or `None` for a helper kernel
/// that has no runtime struct.
#[cfg(any(test, feature = "cuda-driver"))]
fn uniform_struct_body(source: &str) -> Option<&str> {
    let marker = "struct Uniforms {";
    let start = source.find(marker)? + marker.len();
    let rest = &source[start..];
    let end = rest.find("};")?;
    Some(&rest[..end])
}

/// Fails on a `long` that is not the first token of `long long`: card-C's
/// `long` follows the host ABI (32 bits under LLP64), so it must never carry a
/// uniform field or a 64-bit index.
#[cfg(any(test, feature = "cuda-driver"))]
fn assert_no_host_width_long(source: &str) -> Result<(), String> {
    let tokens: Vec<&str> = source
        .split(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
        .collect();
    let mut index = 0;
    while index < tokens.len() {
        if tokens[index] == "long" {
            if tokens.get(index + 1).copied() != Some("long") {
                return Err(String::from("host-width `long` in emitted card-C"));
            }
            index += 2;
        } else {
            index += 1;
        }
    }
    Ok(())
}

/// The number of [`Target::word`]-sized fields a `struct Uniforms` body declares.
#[cfg(any(test, feature = "cuda-driver"))]
fn uniform_word_count(source: &str) -> Result<usize, String> {
    let Some(body) = uniform_struct_body(source) else {
        return Ok(0);
    };
    let word_c = word_c(&Target::CUDA).map_err(|error| error.to_string())?;
    let mut total = 0usize;
    for field in body
        .split(';')
        .map(str::trim)
        .filter(|field| !field.is_empty())
    {
        if !field.starts_with(word_c) {
            return Err(format!("a uniform field is not {word_c}: `{field}`"));
        }
        let mut count = 1usize;
        let mut rest = field;
        while let Some(open) = rest.find('[') {
            let Some(close) = rest[open..].find(']').map(|close| close + open) else {
                return Err(format!("an array field has no closing extent: `{field}`"));
            };
            let Ok(extent) = rest[open + 1..close].parse::<usize>() else {
                return Err(format!("an array extent is not a literal: `{field}`"));
            };
            count *= extent;
            rest = &rest[close + 1..];
        }
        total += count;
    }
    Ok(total)
}

/// Checks one emitted kernel's `Uniforms` against its host pack: every field is
/// [`word_c`], every 64-bit index is `long long`, and the packed byte length is
/// the struct's word count times [`Target::word`]'s width. Shared by the crate's tests
/// and the public conformance benchmark so the two cannot drift.
///
/// # Errors
/// A named field, a bare `long`, or a packed length that disagrees.
#[cfg(any(test, feature = "cuda-driver"))]
pub fn check_uniform_abi(kernel: &CudaKernel, packed: &[u8]) -> Result<usize, String> {
    assert_no_host_width_long(&kernel.source)?;
    for stage in &kernel.prologue {
        assert_no_host_width_long(&stage.source)?;
    }
    let words = uniform_word_count(&kernel.source)?;
    let word_bytes = word_bytes(&Target::CUDA).map_err(|error| error.to_string())?;
    let expected = words * word_bytes;
    if expected != packed.len() {
        return Err(format!(
            "{words} device words of {word_bytes} bytes, {} host bytes",
            packed.len()
        ));
    }
    Ok(words)
}

fn render_leaf(
    target: Target,
    resolved: &BoundOp,
    entry: &str,
    constant: Option<f32>,
) -> Result<String, EmitError> {
    let element_type = type_token(target, resolved.node, resolved.dtype)?;
    let word_c = word_c(&target)?;
    let mut source = String::new();
    preamble(target, &mut source, element_type);
    source.push_str(&format!(
        "struct Uniforms {{ {word_c} total_elements; }};\n\n"
    ));
    kernel_signature(target, &mut source, &[], 0, 0, entry, element_type);
    source.push_str("    if (gid >= u.total_elements) { return; }\n");
    match constant {
        Some(value) => source.push_str(&format!(
            "    out[gid] = ({element_type}){};\n",
            cuda_float_literal(value)
        )),
        None => source.push_str(&format!("    out[gid] = ({element_type})gid;\n")),
    }
    source.push_str("}\n");
    Ok(source)
}

/// Most threads one block holds: `maxThreadsPerBlock` is 1024 on both every
/// NVIDIA part `emit_cuda` targets and every AMD part `emit_hip` targets.
pub(crate) const MAX_BLOCK_WIDTH: u64 = 1024;

/// Block width of the `MoeTopK` kernel: `expert_count` rounded up to whole
/// warps, so every `__shfl_xor_sync` reduces a full warp and the padding
/// lanes past `expert_count` are masked rather than divergent.
fn moe_block_width(target: Target, expert_count: u64) -> u64 {
    expert_count.div_ceil(target.wave).max(1) * target.wave
}

/// [`BoundOpKind::MoeTopK`]'s fused kernel, the CUDA port of
/// [`crate::msl`]'s `render_moe_topk`: one block per token, `top_k` rounds of
/// take-the-maximum-with-exclusion. A warp reduces with `__shfl_xor_sync`, one
/// value per warp crosses through shared memory, and two `__syncthreads` per
/// round publish the warp maxima and the warp winners.
///
/// Ties resolve to the HIGHER index (`max` over `masked == max_value ? tid : 0`; a NaN row with no
/// matching lane routes to expert 0, as the unfused `ReduceInit::Zero` reduce does),
/// and exclusion removes EVERY expert tied with the round's maximum -- both
/// exactly as the Metal arm and `proxima_tensor::cpu::run_moe_topk` do. The
/// candidate guard `tid < expert_count` keeps a padding lane (held at `-inf`)
/// from winning a row whose real scores are all `-inf`.
///
/// Arguments after the `Uniforms` slot are the `2 * top_k` extra outputs, then
/// the stacked pair when present, in `moe_topk_extra_outputs` order.
fn render_moe_topk(target: Target, resolved: &BoundOp, entry: &str) -> Result<String, EmitError> {
    let BoundOpKind::MoeTopK {
        expert_count,
        top_k,
        stacked,
        weighting,
        ..
    } = &resolved.kind
    else {
        return Err(EmitError::RenderKindMismatch {
            node: resolved.node,
            expected: "moe_topk",
            found: resolved.kind.name(),
        });
    };
    let selected_score = weighting.reads_weight_scores();
    let block_width = moe_block_width(target, *expert_count);
    if block_width > MAX_BLOCK_WIDTH {
        return Err(EmitError::WideGridUnsupported {
            node: resolved.node,
            reason: "its reduction is coherent only inside the one block it runs as, and expert_count exceeds one block",
        });
    }
    let expert_count = *expert_count;
    let top_k = *top_k;
    let extra_count = 2 * top_k;
    let num_warps = block_width / target.wave;
    let warp_shift = target.warp_shift();
    let lane_bits = target.lane_bits();
    let shuffle_start = target.wave / 2;
    let mask = target.lane_mask();
    let word_c = word_c(&target)?;
    let mut source = String::new();
    preamble(target, &mut source, "float");
    source.push_str(&format!("struct Uniforms {{ {word_c} unused; }};\n\n"));
    let weight_scores_parameter = if selected_score {
        "    const float* __restrict__ weight_scores,\n"
    } else {
        ""
    };
    source.push_str(&format!(
        "extern \"C\" __global__ void {entry}(\n    const float* __restrict__ scores,\n{weight_scores_parameter}    float* __restrict__ route0,\n    const Uniforms* __restrict__ u_ptr"
    ));
    for index in 0..extra_count {
        source.push_str(&format!(",\n    float* __restrict__ extra{index}"));
    }
    if stacked.is_some() {
        source.push_str(
            ",\n    float* __restrict__ stacked_routes,\n    float* __restrict__ stacked_weights",
        );
    }
    source.push_str(") {\n");
    source.push_str(&target.entry_wave_guard());
    let extra_params: Vec<String> = (0..extra_count)
        .map(|index| format!("extra{index}"))
        .collect();
    let stacked_writes = if stacked.is_some() {
        "            stacked_routes[(long long)token * top_k + round] = (float)winner_index;\n\
         \x20           stacked_weights[(long long)token * top_k + round] = weight;\n"
    } else {
        ""
    };
    // the sigmoid weight is the unbiased score summed over the lanes tied at the round's maximum,
    // so it rides the winner-index exchange: one extra warp sum, published before the same barrier
    let (weight_declarations, weight_load, weight_publish, weight_expression) = if selected_score {
        (
            "    __shared__ float warp_weight[num_warps];\n",
            "    const float weight_score = (tid < expert_count) ? weight_scores[(long long)token * expert_count + tid] : 0.0f;\n",
            format!(
                "        float lane_weight = (masked == max_value && tid < expert_count) ? weight_score : 0.0f;\n\
                 \x20       for (int offset = {shuffle_start}; offset > 0; offset >>= 1) {{ lane_weight += __shfl_xor_sync({mask}, lane_weight, offset); }}\n\
                 \x20       if (lane == 0) {{ warp_weight[warp_id] = lane_weight; }}\n"
            ),
            "float weight = 0.0f; for (unsigned int warp = 0; warp < num_warps; warp++) { weight += warp_weight[warp]; }",
        )
    } else {
        (
            "",
            "",
            String::new(),
            "const float weight = expf(max_value - max0);",
        )
    };
    source.push_str(&format!(
        "    constexpr unsigned int expert_count = {expert_count}u;\n\
         \x20   constexpr unsigned int top_k = {top_k}u;\n\
         \x20   constexpr unsigned int num_warps = {num_warps}u;\n\
         \x20   float* extras[{extra_count}] = {{ {extras} }};\n\
         \x20   const float negative_infinity = -__int_as_float(0x7f800000);\n\
         \x20   __shared__ float warp_max[num_warps];\n\
         \x20   __shared__ int warp_index[num_warps];\n\
         {weight_declarations}\
         \x20   const unsigned int token = blockIdx.x;\n\
         \x20   const unsigned int tid = threadIdx.x;\n\
         \x20   const unsigned int warp_id = tid >> {warp_shift};\n\
         \x20   const unsigned int lane = tid & {lane_bits}u;\n\
         \x20   float masked = (tid < expert_count) ? scores[(long long)token * expert_count + tid] : negative_infinity;\n\
         {weight_load}\
         \x20   float max0 = 0.0f;\n\
         \x20   float weight_total = 0.0f;\n\
         \x20   for (unsigned int round = 0; round < top_k; round++) {{\n\
         \x20       float lane_max = masked;\n\
         \x20       for (int offset = {shuffle_start}; offset > 0; offset >>= 1) {{ lane_max = fmaxf(lane_max, __shfl_xor_sync({mask}, lane_max, offset)); }}\n\
         \x20       if (lane == 0) {{ warp_max[warp_id] = lane_max; }}\n\
         \x20       __syncthreads();\n\
         \x20       float max_value = warp_max[0];\n\
         \x20       for (unsigned int warp = 1; warp < num_warps; warp++) {{ max_value = fmaxf(max_value, warp_max[warp]); }}\n\
         \x20       int candidate = (masked == max_value && tid < expert_count) ? (int)tid : 0;\n\
         \x20       for (int offset = {shuffle_start}; offset > 0; offset >>= 1) {{ candidate = max(candidate, __shfl_xor_sync({mask}, candidate, offset)); }}\n\
         \x20       if (lane == 0) {{ warp_index[warp_id] = candidate; }}\n\
         {weight_publish}\
         \x20       __syncthreads();\n\
         \x20       int winner_index = warp_index[0];\n\
         \x20       for (unsigned int warp = 1; warp < num_warps; warp++) {{ winner_index = max(winner_index, warp_index[warp]); }}\n\
         \x20       if (round == 0) {{ max0 = max_value; }}\n\
         \x20       if (tid == 0) {{\n\
         \x20           {weight_expression}\n\
         \x20           weight_total += weight;\n\
         \x20           if (round == 0) {{ route0[token] = (float)winner_index; }} else {{ extras[round - 1][token] = (float)winner_index; }}\n\
         \x20           extras[(top_k - 1) + round][token] = weight;\n\
         {stacked_writes}\
         \x20           if (round == top_k - 1) {{ extras[{extra_count} - 1][token] = weight_total; }}\n\
         \x20       }}\n\
         \x20       if (masked == max_value) {{ masked = negative_infinity; }}\n\
         \x20   }}\n\
         }}\n",
        extras = extra_params.join(", ")
    ));
    Ok(source)
}

pub(crate) fn cuda_float_literal(value: f32) -> String {
    if value.is_nan() {
        "NAN".to_string()
    } else if value == f32::INFINITY {
        "__int_as_float(0x7f800000)".to_string()
    } else if value == f32::NEG_INFINITY {
        "-__int_as_float(0x7f800000)".to_string()
    } else {
        format!("{value:?}f")
    }
}

/// Which scalar a kernel holds one element of a dtype in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeviceClass {
    Half,
    Bfloat,
    /// A 4-byte word the kernel computes in; the host narrows through the layout codec.
    Word,
}

/// The device scalar of a dtype: its [`DeviceClass`] and the bytes one element occupies in a
/// device buffer. [`type_token`] and the executor's buffer sizing read this one decision, so the
/// element type the kernel indexes and the bytes the buffer holds cannot disagree.
///
/// Teaching pointer: the class comes from `crate::msl::layout_render::hardware_stage_type` (the
/// Metal hardware-type table, compared field by field) and the bytes from the same table's row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeviceScalar {
    pub(crate) class: DeviceClass,
    pub(crate) bytes: usize,
    /// The hardware-table scalar name of the row `bytes` came from; for `Word` it is the token.
    pub(crate) scalar: &'static str,
}

/// The Word-class device scalar: the one every layout without a narrower hardware type is computed in.
pub(crate) fn word_scalar() -> Option<DeviceScalar> {
    let row = crate::msl::layout_render::hardware_word()?;
    Some(DeviceScalar {
        class: DeviceClass::Word,
        bytes: row.bytes as usize,
        scalar: row.scalar,
    })
}

/// `None` for a layout wider than 32 bits, which no device scalar holds.
pub(crate) fn device_scalar(dtype: DType) -> Option<DeviceScalar> {
    use crate::msl::layout_render::hardware_stage_type;
    let word = word_scalar()?;
    match dtype {
        DType::Layout(layout) if layout.width() <= 32 => {
            let Some(stage) = hardware_stage_type(&layout) else {
                return Some(word);
            };
            let (bytes, scalar) = (stage.bytes as usize, stage.scalar);
            Some(match stage.scalar {
                "half" => DeviceScalar {
                    class: DeviceClass::Half,
                    bytes,
                    scalar,
                },
                "bfloat" => DeviceScalar {
                    class: DeviceClass::Bfloat,
                    bytes,
                    scalar,
                },
                _ => word,
            })
        }
        DType::Bool => Some(word),
        DType::Layout(_) => None,
    }
}

/// `__half` and `__nv_bfloat16` where the layout's fields equal binary16's and bfloat16's, `float`
/// for every other layout (the kernel computes in binary32 and the host narrows through the
/// layout codec at the buffer boundary, as on Metal). A mapping over [`device_scalar`].
pub(crate) fn type_token(
    target: Target,
    node: NodeId,
    dtype: DType,
) -> Result<&'static str, EmitError> {
    let dialect = Cuda { target };
    let narrow = match dtype {
        DType::Layout(layout) => {
            HardwareScalar::of(&dialect, &layout).and_then(|row| dialect.token(row))
        }
        _ => None,
    };
    match (device_scalar(dtype), narrow) {
        (
            Some(DeviceScalar {
                class: DeviceClass::Word,
                scalar,
                ..
            }),
            _,
        ) => Ok(scalar),
        (Some(_), Some(token)) => Ok(token),
        (Some(_), None) | (None, _) => Err(EmitError::UnsupportedDType {
            node,
            dtype,
            backend: target.language_name(),
        }),
    }
}

fn validate_body(node: NodeId, body: &ComposedBody) -> Result<(), EmitError> {
    for step in &body.steps {
        let expected = step.op.arity();
        let found = step.args.len();
        if expected != found {
            return Err(EmitError::ArityMismatch {
                node,
                expected,
                found,
            });
        }
    }
    Ok(())
}

fn validate(resolved: &BoundOp) -> Result<(), EmitError> {
    validate_body(resolved.node, resolved.element_body())?;
    if let BoundOpKind::Reduce {
        reduce_op,
        keep,
        out_scatter,
        epilogue_body,
        epilogue_operands,
        ..
    } = &resolved.kind
    {
        if out_scatter.is_some() {
            return Err(EmitError::ScatterNotSupported {
                node: resolved.node,
            });
        }
        if matches!(reduce_op, ScalarOp::Select) {
            return Err(EmitError::ReductionBodyIsSelect {
                node: resolved.node,
            });
        }
        // `render_reduce` (this module's `Keep::Reduce` renderer) now folds
        // `BoundOpKind::Reduce::epilogue_body` into its output write via
        // `push_reduce_epilogue_write`, mirroring `crate::msl`/`crate::wgsl`.
        // Scan's renderer (`render_scan`) has no such write hook yet -- same
        // "no renderer, reject" contract, scoped to the one shape still
        // missing it.
        if *keep == Keep::Scan && !reduce_epilogue_is_identity(epilogue_body, epilogue_operands) {
            return Err(EmitError::CudaUnsupportedOpKind {
                node: resolved.node,
                kind: "scan with a fused epilogue",
            });
        }
        if *keep == Keep::Scan && resolved.extents.is_empty() {
            return Err(EmitError::EmptyScan {
                node: resolved.node,
            });
        }
    }
    Ok(())
}

/// Threads that cooperate on one output row of a cooperative reduce. A
/// broadcast-epilogue reduce over a single row (the decode-shaped norm) has one
/// warp's worth of latency to hide, so it takes a whole block; every other
/// cooperative reduce keeps one warp per output.
const MAX_BLOCK_REDUCE_WIDTH: u64 = 1024;

/// Elements each thread folds serially before the block merge; the per-element fold is
/// latency-bound, so the block widens until each thread owns this few.
const BLOCK_REDUCE_ELEMENTS_PER_THREAD: u64 = 4;

/// Warps that share one attention vector (one query row of one head): each walks a
/// strided subset of the keys and the block merges their softmax states.
pub(crate) const ATTENTION_WARPS: u64 = 4;

/// [`ATTENTION_WARPS`] warps of THIS target's width. The attention bodies
/// themselves hardwire a 32-lane sub-warp, so a target with any other
/// wavefront never renders them; this stays a value, not a const, so the
/// block arithmetic cannot silently disagree with the text.
pub(crate) const fn attention_block_width(target: Target) -> u64 {
    ATTENTION_WARPS * target.wave
}

/// The split-attention path ([`crate::cuda::split_attention`]) exists only for
/// the artifact-assembly target, so its width is the CUDA one by construction.
pub(crate) const ATTENTION_BLOCK_WIDTH: u64 = attention_block_width(Target::CUDA);

const LANE_MAJOR_WARPS: u64 = 4;

pub(crate) const fn lane_major_block_width(target: Target) -> u64 {
    LANE_MAJOR_WARPS * target.wave
}

/// A broadcast-epilogue reduce whose reduction axis is strided for every operand while the
/// last output axis is the contiguous one: lanes then own consecutive output elements, so
/// every operand load and every epilogue store of a warp lands in one cache line, and the
/// block's warps split the reduction and merge through shared memory.
fn lane_major_reduce(resolved: &BoundOp, quantized: &[Option<Codec>]) -> bool {
    let BoundOpKind::Reduce {
        keep: Keep::Reduce,
        output_axes,
        epilogue_body,
        epilogue_operands,
        epilogue_broadcast_axes,
        ..
    } = &resolved.kind
    else {
        return false;
    };
    let reduce_dims = reduction_dims(resolved, output_axes);
    let (Some(&last_output), [reduce_dim]) = (output_axes.last(), reduce_dims.as_slice()) else {
        return false;
    };
    let operands = resolved.operands();
    let kept_rows: u64 = output_axes
        .iter()
        .map(|dim| resolved.extents[usize::from(*dim)])
        .product();
    !epilogue_broadcast_axes.is_empty()
        && kept_rows > 1
        && quantized.iter().all(Option::is_none)
        && gather_count(resolved) == 0
        && !reduce_epilogue_is_identity(epilogue_body, epilogue_operands)
        && index32_reach_fits(resolved.extents[usize::from(*reduce_dim)])
        && operands
            .iter()
            .all(|(_, layout, _)| layout.stride(*reduce_dim) != 1)
        && operands
            .iter()
            .any(|(_, layout, _)| layout.stride(last_output) == 1)
}

fn cooperative_width(target: Target, resolved: &BoundOp, quantized: &[Option<Codec>]) -> u64 {
    let BoundOpKind::Reduce {
        output_axes,
        keep: Keep::Reduce,
        ..
    } = &resolved.kind
    else {
        return target.wave;
    };
    if lane_major_reduce(resolved, quantized) {
        return lane_major_block_width(target);
    }
    if broadcast_reduce_takes_block(resolved, quantized) {
        let reduction_total: u64 = reduction_dims(resolved, output_axes)
            .iter()
            .map(|dim| resolved.extents[*dim as usize])
            .product();
        reduce_block_width(
            reduction_total,
            BLOCK_REDUCE_ELEMENTS_PER_THREAD,
            target.wave,
            MAX_BLOCK_REDUCE_WIDTH,
        )
    } else {
        target.wave
    }
}

fn grid_threads(
    target: Target,
    resolved: &BoundOp,
    numeric_policy: NumericPolicy,
    cooperative: bool,
    lane_major: bool,
    row_tile: Option<usize>,
    reduce_width: u64,
) -> Result<u64, EmitError> {
    let extents_product = || checked_product(resolved.node, resolved.extents.iter().copied());
    match &resolved.kind {
        BoundOpKind::Elementwise { .. } => extents_product(),
        BoundOpKind::Reduce {
            output_axes,
            epilogue_broadcast_axes,
            keep: Keep::Reduce,
            ..
        } => {
            let kept_rows: u64 = output_axes
                .iter()
                .map(|dim| resolved.extents[*dim as usize])
                .product();
            if lane_major {
                return checked_product(
                    resolved.node,
                    [
                        kept_rows.div_ceil(target.wave),
                        lane_major_block_width(target),
                    ],
                );
            }
            let row_per_warp = cooperative && kept_rows > 1;
            let output_total: u64 = if epilogue_broadcast_axes.is_empty() || row_per_warp {
                checked_product(
                    resolved.node,
                    output_axes.iter().enumerate().map(|(position, dim)| {
                        let extent = resolved.extents[*dim as usize];
                        if row_tile == Some(position) {
                            extent.div_ceil(ROW_TILE as u64)
                        } else {
                            extent
                        }
                    }),
                )?
            } else {
                extents_product()?
            };
            if cooperative {
                let warps = if epilogue_broadcast_axes.is_empty() || row_per_warp {
                    output_total
                } else {
                    kept_rows
                };
                checked_product(resolved.node, [warps, reduce_width])
            } else {
                Ok(output_total)
            }
        }
        BoundOpKind::Reduce {
            keep: Keep::Scan, ..
        } => {
            let rank = resolved.extents.len();
            checked_product(
                resolved.node,
                resolved.extents[..rank.saturating_sub(1)].iter().copied(),
            )
        }
        // `CachedAttention`/`GatedDeltaNet`/`RoundBatchedReduce`/
        // `CachedSoftmaxWeights` never reach this function in practice --
        // `emit_cuda`'s own match on `resolved.kind` returns
        // `EmitError::CudaUnsupportedOpKind` for each before `grid_threads`
        // is ever called. Grouped with `Iota`/`Constant` only to satisfy
        // exhaustiveness with a harmless value, never a real dispatch shape.
        BoundOpKind::MoeTopK { expert_count, .. } => checked_product(
            resolved.node,
            [
                resolved.extents.iter().product::<u64>(),
                moe_block_width(target, *expert_count),
            ],
        ),
        BoundOpKind::CachedAttention {
            query_rows,
            kv_heads,
            query_groups,
            ..
        } => match cached_attention_tile_rows(&resolved.kind, numeric_policy) {
            Some(tile_rows) => checked_product(
                resolved.node,
                [
                    query_rows.div_ceil(tile_rows),
                    *kv_heads,
                    attention_block_width(target),
                ],
            ),
            None => checked_product(
                resolved.node,
                [
                    *query_rows,
                    *kv_heads,
                    *query_groups,
                    attention_block_width(target),
                ],
            ),
        },
        BoundOpKind::Iota
        | BoundOpKind::Constant { .. }
        | BoundOpKind::GatedDeltaNet { .. }
        | BoundOpKind::TopFractionSelect { .. }
        | BoundOpKind::RoundBatchedReduce { .. }
        | BoundOpKind::CachedSoftmaxWeights { .. }
        | BoundOpKind::BlockQuantize { .. }
        | BoundOpKind::ElementwiseTwin { .. } => extents_product(),
    }
}

/// Whether `resolved` is a `Keep::Reduce` fold whose `reduce_op` is
/// associative and commutative and whose gathered operands (if any) are
/// invariant over the reduction — the same set `crate::msl::reduce_is_cooperative`
/// picks for a SIMD-group cooperative fold: `Subtract`/`Divide` are not
/// associative, so reordering their combination across lanes is wrong, not
/// merely imprecise.
fn reduce_is_cooperative(
    resolved: &BoundOp,
    _quantized: &[Option<Codec>],
    numeric_policy: NumericPolicy,
) -> bool {
    match &resolved.kind {
        BoundOpKind::Reduce {
            keep: Keep::Reduce,
            reduce_op,
            output_axes,
            ..
        } => {
            // Bit-exact mode retains the reference accumulation order for
            // packed dots. Relaxed mode explicitly permits the warp fold;
            // the packed decode is still deterministic, but its reordered
            // f32 accumulation is a numeric-policy decision rather than an
            // unconditional backend rewrite.
            admit(numeric_policy, NumericRewrite::TreeReduce).is_ok()
                && gather_is_reduction_invariant(resolved, output_axes)
                && is_cooperative_reduce_op(*reduce_op)
        }
        _ => false,
    }
}

/// The `__shfl_down_sync` tree-reduction step for one cooperative
/// `reduce_op` — CUDA has no single builtin analogous to MSL's `simd_sum`/
/// `simd_max`, so the combine is a five-step butterfly reduction over
/// `__shfl_down_sync` instead of one call; see [`push_cooperative_reduce_body`]
/// for where this is spliced.
fn shuffle_combine_expr(
    node: NodeId,
    op: ScalarOp,
    accumulator: &str,
    shuffled: &str,
) -> Result<String, EmitError> {
    match op {
        ScalarOp::Add => Ok(format!("{accumulator} + {shuffled}")),
        ScalarOp::Multiply => Ok(format!("{accumulator} * {shuffled}")),
        ScalarOp::Maximum => Ok(format!("fmaxf({accumulator}, {shuffled})")),
        ScalarOp::Minimum => Ok(format!("fminf({accumulator}, {shuffled})")),
        ScalarOp::Identity
        | ScalarOp::Subtract
        | ScalarOp::Divide
        | ScalarOp::Negate
        | ScalarOp::Reciprocal
        | ScalarOp::Exponential
        | ScalarOp::Logarithm
        | ScalarOp::SquareRoot
        | ScalarOp::Tanh
        | ScalarOp::Erf
        | ScalarOp::Greater
        | ScalarOp::Equal
        | ScalarOp::Select => Err(EmitError::NonCooperativeReduceOp {
            node,
            op: op_token(op),
        }),
    }
}

/// This language's own [`crate::identity::kernel_identity`] — see that
/// module's doc for the full union of axes folded in and why. No CUDA
/// driver exists yet (this crate emits source only), so nothing currently
/// caches by this string, but it is still the name embedded literally in
/// emitted CUDA source, and gains the same fix `crate::wgsl::entry_name`
/// does: per-operand packed codec, which `crate::cuda`'s own `packed_
/// element_expr` already renders a distinct body for, and dtype width
/// class — this census's own finding, neither was folded in before.
///
/// The `_gid64` suffix names the index form the emitted text carries (`long long gid`
/// built from `blockIdx.x * blockDim.x` in 64 bits). The entry name doubles as
/// the cache identity a driver keys compiled modules on, and this text changed
/// for every kernel at every size when the 32-bit multiply was widened, so a
/// module compiled from the earlier text can never be served for this one.
/// `_gid64c8` marks the revision whose cooperative reduce hoists Q6_K chunks.
fn entry_name(
    target: Target,
    resolved: &BoundOp,
    packed_operands: &PackedOperands,
    quantized: &[Option<Codec>],
    numeric_policy: NumericPolicy,
    device: EmitDevice,
) -> String {
    let identity = crate::identity::kernel_identity(
        target.language,
        resolved,
        packed_operands,
        crate::identity::MetalOnlyExtras::default(),
        // the cached-attention kernel text (`cuda_cached_attention`) carries no
        // numeric-policy value, so the default never varies this identity string
        proxima_numeric::NumericPolicy::default(),
    );
    format!(
        "{identity}{}{}",
        target.entry_token(),
        text_plan_token(target, resolved, quantized, numeric_policy, device)
    )
}

/// The extent-dependent choices that select a reduce kernel's emitted text: which
/// matvec, gemm, row-tile or lane-major body the op's current extents qualify for.
fn text_plan_token(
    target: Target,
    resolved: &BoundOp,
    quantized: &[Option<Codec>],
    numeric_policy: NumericPolicy,
    device: EmitDevice,
) -> String {
    let activation_token =
        if numeric_policy.activation_quantization && q4_0_matvec(resolved, quantized).is_some() {
            ACTIVATION_QUANTIZED_MATVEC_TOKEN
        } else {
            ""
        };
    let revision = if let Some(plan) = target
        .card_asm
        .then(|| staged_matvec_plan(target, resolved, quantized, numeric_policy, device))
        .flatten()
    {
        let source = match (plan.scratch, plan.external.is_some()) {
            (_, true) => "q",
            (true, false) => "g",
            (false, false) => "",
        };
        let gathered = if plan.gather.is_some() {
            STAGED_GATHER_TOKEN
        } else {
            ""
        };
        let per_slot = if plan.activation_per_slot {
            STAGED_SLOT_ACTIVATION_TOKEN
        } else {
            ""
        };
        format!(
            "_smv{}x{}{source}{gathered}{per_slot}_gid64c9",
            staged_matvec::STAGED_WARPS,
            plan.rows
        )
    } else if let Some(plan) = target
        .card_asm
        .then(|| mma_gemm_plan(resolved, quantized, numeric_policy))
        .flatten()
    {
        match &plan.int8 {
            Some(int8) => format!("_mma8x8x16s8c{}_gid64c9", int8.chunks),
            None => {
                let single = if plan.single_activation { "h" } else { "" };
                let plain = if plan.plain_weight { "p" } else { "" };
                format!("_mma16x8x8{single}{plain}_gid64c9")
            }
        }
    } else if target
        .card_asm
        .then(|| row_tile_axis(resolved, quantized, numeric_policy))
        .flatten()
        .is_some()
    {
        format!("_rt{ROW_TILE}_gid64c9")
    } else if reduce_is_cooperative(resolved, quantized, numeric_policy)
        && lane_major_reduce(resolved, quantized)
    {
        let wave_token = if target.wave == 32 {
            String::new()
        } else {
            format!("w{}", target.wave)
        };
        format!("_lm{LANE_MAJOR_WARPS}{wave_token}_gid64c9")
    } else {
        String::from("_gid64c8")
    };
    let lean_gather_token = if reduce_is_cooperative(resolved, quantized, numeric_policy)
        && lean_gathered_reduce(resolved, quantized)
    {
        LEAN_GATHER_TOKEN
    } else {
        ""
    };
    format!("{activation_token}{revision}{lean_gather_token}")
}

/// Entry-name token for the cooperative reduce whose lean loop folds the hoisted
/// gather base into the row base (PROXNUM-311).
const LEAN_GATHER_TOKEN: &str = "_lg1";

/// Entry-name token for the staged matvec whose row address carries the selected expert's
/// gather base, so a module compiled from the ungathered staged text is never served for it.
const STAGED_GATHER_TOKEN: &str = "_sg1";

/// Entry-name token for the staged matvec whose rows each read their own slot's quantized
/// activation, so a module compiled from the shared-activation text is never served for it.
const STAGED_SLOT_ACTIVATION_TOKEN: &str = "_ss1";

/// The `(weight, activation)` operand slots of a Q4_0-weight matvec that the
/// int8-activation `dp4a` body can serve: one `Multiply` over exactly two
/// operands, add-reduced from `Zero`, with no gather and no fused epilogue,
/// the weight packed as Q4_0 and the activation unpacked and constant across
/// every output row. Either operand order matches.
fn q4_0_matvec(resolved: &BoundOp, quantized: &[Option<Codec>]) -> Option<(usize, usize)> {
    let BoundOpKind::Reduce {
        reduce_op: ScalarOp::Add,
        init: ReduceInit::Zero,
        keep: Keep::Reduce,
        output_axes,
        epilogue_body,
        epilogue_operands,
        operands,
        ..
    } = &resolved.kind
    else {
        return None;
    };
    let [only_step] = resolved.element_body().steps.as_slice() else {
        return None;
    };
    let is_two_operand_multiply = only_step.op == ScalarOp::Multiply
        && only_step.args == [StepArg::Operand(0), StepArg::Operand(1)];
    let (weight_slot, activation_slot) = match quantized {
        [Some(Codec::Q4_0), None] => (0, 1),
        [None, Some(Codec::Q4_0)] => (1, 0),
        _ => return None,
    };
    let (_, activation_layout, _) = operands.get(activation_slot)?;
    let activation_is_broadcast = output_axes
        .iter()
        .all(|axis| activation_layout.stride(*axis) == 0);
    (is_two_operand_multiply
        && gather_count(resolved) == 0
        && reduce_epilogue_is_identity(epilogue_body, epilogue_operands)
        && activation_is_broadcast)
        .then_some((weight_slot, activation_slot))
}

fn scalar_op_expr(op: ScalarOp, args: &[&str]) -> String {
    match op {
        ScalarOp::Identity => (*args.first().unwrap_or(&"0.0f")).into(),
        ScalarOp::Add => format!("({} + {})", args[0], args[1]),
        ScalarOp::Subtract => format!("({} - {})", args[0], args[1]),
        ScalarOp::Multiply => format!("({} * {})", args[0], args[1]),
        ScalarOp::Divide => format!("({} / {})", args[0], args[1]),
        ScalarOp::Maximum => format!("fmaxf({}, {})", args[0], args[1]),
        ScalarOp::Minimum => format!("fminf({}, {})", args[0], args[1]),
        ScalarOp::Negate => format!("(-{})", args[0]),
        ScalarOp::Reciprocal => format!("(1.0f / {})", args[0]),
        ScalarOp::Exponential => format!("expf({})", args[0]),
        ScalarOp::Logarithm => format!("logf({})", args[0]),
        ScalarOp::SquareRoot => format!("sqrtf({})", args[0]),
        ScalarOp::Tanh => format!("tanhf({})", args[0]),
        ScalarOp::Erf => format!("proxima_erf({})", args[0]),
        ScalarOp::Greater => format!("(({} > {}) ? 1.0f : 0.0f)", args[0], args[1]),
        ScalarOp::Equal => format!("((fabsf({} - {}) == 0.0f) ? 1.0f : 0.0f)", args[0], args[1]),
        ScalarOp::Select => format!("(({} != 0.0f) ? {} : {})", args[0], args[1], args[2]),
    }
}

/// `(init expression, seeded-from-the-start)` — ports
/// `crate::msl::fold_init_tokens`. The infinity values use CUDA's bit-cast
/// builtin rather than relying on an `INFINITY` macro in NVRTC headers.
fn fold_init_tokens(init: ReduceInit) -> (&'static str, &'static str) {
    match init {
        ReduceInit::Zero => ("0.0f", "true"),
        ReduceInit::One => ("1.0f", "true"),
        ReduceInit::NegativeInfinity => ("-__int_as_float(0x7f800000)", "true"),
        ReduceInit::PositiveInfinity => ("__int_as_float(0x7f800000)", "true"),
        ReduceInit::FirstElement => ("0.0f", "false"),
    }
}

/// The algebraic identity `op` folds against without changing a value —
/// ports `crate::msl::cooperative_identity_token`. Every warp lane but lane
/// 0 seeds its private accumulator with this rather than the `BoundOp`'s own
/// `ReduceInit`, so folding it into the final `__shfl_down_sync` combine can
/// never perturb the result.
fn cooperative_identity_token(node: NodeId, op: ScalarOp) -> Result<&'static str, EmitError> {
    match op {
        ScalarOp::Add => Ok("0.0f"),
        ScalarOp::Multiply => Ok("1.0f"),
        ScalarOp::Maximum => Ok("-__int_as_float(0x7f800000)"),
        ScalarOp::Minimum => Ok("__int_as_float(0x7f800000)"),
        ScalarOp::Identity
        | ScalarOp::Subtract
        | ScalarOp::Divide
        | ScalarOp::Negate
        | ScalarOp::Reciprocal
        | ScalarOp::Exponential
        | ScalarOp::Logarithm
        | ScalarOp::SquareRoot
        | ScalarOp::Tanh
        | ScalarOp::Erf
        | ScalarOp::Greater
        | ScalarOp::Equal
        | ScalarOp::Select => Err(EmitError::NonCooperativeReduceOp {
            node,
            op: op_token(op),
        }),
    }
}

fn push_body_steps(
    source: &mut String,
    body: &ComposedBody,
    indent: &str,
    element_type: &str,
) -> String {
    crate::epilogue::declare_steps(
        source,
        body,
        "scratch",
        "step",
        scalar_op_expr,
        |source, index, expr| {
            source.push_str(&format!("{indent}{element_type} step{index} = {expr};\n"));
        },
    )
}

/// [`push_body_steps`]'s counterpart for [`BoundOpKind::Reduce::
/// epilogue_body`] — the CUDA sibling of `crate::msl::
/// push_epilogue_body_steps`/`crate::wgsl::push_epilogue_body_steps`, reading
/// `epi_scratch[i]`/`epi_step{k}` instead of `push_body_steps`'s
/// `scratch[i]`/`step{k}` so the epilogue's own operand table never collides
/// with the fold's.
fn push_epilogue_body_steps(
    source: &mut String,
    body: &ComposedBody,
    indent: &str,
    element_type: &str,
) -> String {
    crate::epilogue::declare_steps(
        source,
        body,
        "epi_scratch",
        "epi_step",
        scalar_op_expr,
        |source, index, expr| {
            source.push_str(&format!(
                "{indent}{element_type} epi_step{index} = {expr};\n"
            ));
        },
    )
}

fn push_unit_stride_broadcast_loop(
    source: &mut String,
    hoisted: &HoistedEpilogue,
    output_axes: &[u16],
    reduce_dim: u16,
    lane_start: &str,
    lane_step: &str,
) {
    source.push_str("    long long out_row_base = u.out_base;\n");
    for dim in output_axes {
        source.push_str(&format!(
            "    out_row_base += full_coord[{dim}] * u.broadcast_out_strides[{dim}];\n"
        ));
    }
    source.push_str(&format!(
        "    long long out_reduce_stride = u.broadcast_out_strides[{reduce_dim}];\n"
    ));
    source.push_str(&format!(
        "    #pragma unroll 8\n    for (unsigned int r = {lane_start}; r < (unsigned int)u.reduction_total; r += {lane_step}) {{\n"
    ));
    source.push_str(&hoisted.in_loop);
    source.push_str(&format!(
        "        out[out_row_base + (long long)r * out_reduce_stride] = {};\n    }}\n",
        hoisted.value
    ));
}

fn push_unit_stride_fold_header(
    source: &mut String,
    resolved: &BoundOp,
    output_axes: &[u16],
    lane_start: &str,
    lane_step: &str,
) {
    for index in 0..resolved.operands().len() {
        source.push_str(&format!(
            "    long long off_base{index} = u.operand_base[{index}];\n"
        ));
        for dim in output_axes {
            source.push_str(&format!(
                "    off_base{index} += full_coord[{dim}] * u.operand_strides[{index}][{dim}];\n"
            ));
        }
    }
    source.push_str(&format!(
        "    #pragma unroll 8\n    for (unsigned int r = {lane_start}; r < (unsigned int)u.reduction_total; r += {lane_step}) {{\n"
    ));
}

struct HoistedEpilogue {
    before_loop: String,
    in_loop: String,
    value: String,
}

fn push_epilogue_operand_load(
    source: &mut String,
    index: usize,
    rank: usize,
    indent: &str,
    coord: &impl Fn(usize) -> String,
) {
    source.push_str(&format!(
        "{indent}long long epi_off{index} = u.epilogue_operand_base[{index}];\n"
    ));
    for dim in 0..rank {
        source.push_str(&format!(
            "{indent}epi_off{index} += {} * u.epilogue_operand_strides[{index}][{dim}];\n",
            coord(dim)
        ));
    }
    source.push_str(&format!(
        "{indent}epi_scratch[{index}] = epi{index}[epi_off{index}];\n"
    ));
}

fn hoisted_broadcast_epilogue(
    epilogue_body: &ComposedBody,
    epilogue_operands: &[(NodeId, Layout, Option<Lookup>)],
    reduce_dims: &[u16],
    unit_reduce: bool,
    rank: usize,
    element_type: &str,
    indent: &str,
) -> HoistedEpilogue {
    let operand_count = epilogue_operands.len();
    let invariant_operand: Vec<bool> = epilogue_operands
        .iter()
        .map(|operand| epilogue_operand_is_loop_invariant(operand, reduce_dims))
        .collect();
    let mut before_loop = format!("    {element_type} epi_scratch[{}];\n", operand_count + 1);
    let mut in_loop = String::new();
    let outer_coord = |dim: usize| format!("full_coord[{dim}]");
    let inner_coord = |dim: usize| format!("broadcast_full_coord[{dim}]");
    for (index, &invariant) in invariant_operand.iter().enumerate() {
        if invariant {
            push_epilogue_operand_load(&mut before_loop, index, rank, "    ", &outer_coord);
        } else if unit_reduce {
            let reduce_dim = reduce_dims[0];
            push_epilogue_operand_load(&mut before_loop, index, rank, "    ", &outer_coord);
            before_loop.push_str(&format!(
                "    long long epi_base{index} = epi_off{index};\n"
            ));
            in_loop.push_str(&format!(
                "{indent}epi_scratch[{index}] = epi{index}[epi_base{index} + (long long)r * u.epilogue_operand_strides[{index}][{reduce_dim}]];\n"
            ));
        } else {
            push_epilogue_operand_load(&mut in_loop, index, rank, indent, &inner_coord);
        }
    }
    before_loop.push_str(&format!(
        "    epi_scratch[{operand_count}] = accumulator;\n"
    ));
    let value = crate::epilogue::declare_steps_partitioned(
        &mut before_loop,
        &mut in_loop,
        epilogue_body,
        "epi_scratch",
        "epi_step",
        |operand| operand == operand_count || invariant_operand[operand],
        scalar_op_expr,
        |source, index, expr| {
            source.push_str(&format!("    {element_type} epi_step{index} = {expr};\n"));
        },
        |source, index, expr| {
            source.push_str(&format!(
                "{indent}{element_type} epi_step{index} = {expr};\n"
            ));
        },
    );
    HoistedEpilogue {
        before_loop,
        in_loop,
        value,
    }
}

/// Shared write tail for every CUDA reduce renderer that folds an output
/// element ([`push_serial_reduce_body`], [`push_cooperative_reduce_body`]) —
/// the CUDA counterpart of `crate::msl::push_reduce_epilogue_write`/
/// `crate::wgsl::push_reduce_epilogue_write`. `coord` gives the OUTPUT-
/// axis-order coordinate expression for axis `dim`. When the epilogue is the
/// untouched identity default ([`reduce_epilogue_is_identity`]), this emits
/// exactly the one-line `out[...] = accumulator;` write every caller emitted
/// before epilogue fusion existed.
#[allow(clippy::too_many_arguments)]
fn push_reduce_epilogue_write(
    source: &mut String,
    epilogue_body: &ComposedBody,
    epilogue_operands: &[(NodeId, Layout, Option<Lookup>)],
    output_rank: usize,
    element_type: &str,
    indent: &str,
    coord: impl Fn(usize) -> String,
    accumulator_expr: &str,
    out_offset_expr: &str,
) {
    if reduce_epilogue_is_identity(epilogue_body, epilogue_operands) {
        source.push_str(&format!(
            "{indent}out[{out_offset_expr}] = {accumulator_expr};\n"
        ));
        return;
    }
    let epilogue_operand_count = epilogue_operands.len();
    source.push_str(&format!(
        "{indent}{element_type} epi_scratch[{}];\n",
        epilogue_operand_count + 1
    ));
    for index in 0..epilogue_operand_count {
        source.push_str(&format!(
            "{indent}long long epi_off{index} = u.epilogue_operand_base[{index}];\n"
        ));
        for dim in 0..output_rank {
            source.push_str(&format!(
                "{indent}epi_off{index} += {} * u.epilogue_operand_strides[{index}][{dim}];\n",
                coord(dim)
            ));
        }
        source.push_str(&format!(
            "{indent}epi_scratch[{index}] = epi{index}[epi_off{index}];\n"
        ));
    }
    source.push_str(&format!(
        "{indent}epi_scratch[{epilogue_operand_count}] = {accumulator_expr};\n"
    ));
    let epi_value = push_epilogue_body_steps(source, epilogue_body, indent, element_type);
    source.push_str(&format!("{indent}out[{out_offset_expr}] = {epi_value};\n"));
}

/// NVRTC builtin math has no `erf` variant that matches the
/// CPU oracle's bit pattern exactly — the same Abramowitz & Stegun 7.1.26
/// polynomial `crate::msl::PROXIMA_ERF_FN`/`crate::wgsl`'s
/// `PROXIMA_ERF_FN_WGSL` port, restated in CUDA C so all three backends and
/// the CPU interpreter run the identical formula rather than three
/// "close enough" approximations.
const PROXIMA_ERF_FN_CUDA: &str = "\
__device__ __forceinline__ float proxima_erf(float x) {
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float magnitude = fabsf(x);
    float t = 1.0f / fmaf(0.3275911f, magnitude, 1.0f);
    float poly = t * fmaf(fmaf(fmaf(fmaf(1.061405429f, t, -1.453152027f), t, 1.421413741f), t, -0.284496736f), t, 0.254829592f);
    return sign * fmaf(poly, -expf(-magnitude * magnitude), 1.0f);
}
";

pub(crate) fn preamble(target: Target, source: &mut String, element_type: &str) {
    // The packed-codec helpers use the half bit-conversion intrinsics even
    // when the graph's materialized element type is f32.  Keeping this header
    // unconditional makes the emitted translation unit self-contained for
    // NVRTC / hipRTC; only the bfloat header follows the graph's element type.
    source.push_str(&format!("#include <{}>\n", target.fp16_header));
    if element_type == target.bfloat_type {
        source.push_str(&format!("#include <{}>\n", target.bf16_header));
    }
    source.push_str(&target.lane_mask_define());
    source.push('\n');
    source.push_str(PROXIMA_ERF_FN_CUDA);
    source.push('\n');
    source.push_str(Q2K_UNPACK_CUDA);
    source.push('\n');
    source.push_str(Q3K_UNPACK_CUDA);
    source.push('\n');
    source.push_str(Q4K_UNPACK_CUDA);
    source.push('\n');
    source.push_str(Q5K_UNPACK_CUDA);
    source.push('\n');
    source.push_str(Q6K_UNPACK_CUDA);
    source.push('\n');
    source.push_str(Q8_0_UNPACK_CUDA);
    source.push('\n');
    source.push_str(Q4_0_UNPACK_CUDA);
    source.push('\n');
    source.push_str(Q5_0_UNPACK_CUDA);
    source.push('\n');
    source.push_str(Q1_0_UNPACK_CUDA);
    source.push('\n');
    source.push_str(Q2_0_UNPACK_CUDA);
    source.push('\n');
    source.push_str(PTQ1_0_UNPACK_CUDA);
    source.push('\n');
    source.push_str(BF16_UNPACK_CUDA);
    source.push('\n');
}

const Q2K_UNPACK_CUDA: &str = r#"
__device__ __forceinline__ float q2k_element(const unsigned char *block, unsigned int index) {
    const unsigned char *scales = block;
    const unsigned char *qs = block + 16;
    unsigned short d_bits = (unsigned short)((unsigned int)block[80] | ((unsigned int)block[81] << 8));
    unsigned short dmin_bits = (unsigned short)((unsigned int)block[82] | ((unsigned int)block[83] << 8));
    float d = __half2float(__ushort_as_half(d_bits));
    float dmin = __half2float(__ushort_as_half(dmin_bits));
    unsigned int chunk = index / 128u;
    unsigned int within = index % 128u;
    unsigned int group = within / 32u;
    unsigned int local = within % 32u;
    unsigned int sub_block = chunk * 8u + group * 2u + (local >= 16u ? 1u : 0u);
    unsigned char scale_min = scales[sub_block];
    float scale = d * (float)(scale_min & 0x0Fu);
    float minimum = dmin * (float)(scale_min >> 4u);
    unsigned char level = (qs[chunk * 32u + local] >> (2u * group)) & 0x03u;
    return scale * (float)level - minimum;
}
"#;

const Q3K_UNPACK_CUDA: &str = r#"
__device__ __forceinline__ int q3k_unpack_scale(const unsigned char *scales, unsigned int sub_block) {
    unsigned char low = (sub_block < 8u) ? (scales[sub_block] & 0x0Fu) : (scales[sub_block - 8u] >> 4u);
    unsigned char high = (scales[8u + sub_block % 4u] >> (2u * (sub_block / 4u))) & 0x03u;
    return (int)(low | (high << 4u)) - 32;
}
struct q3k_header_cuda { float scale; unsigned char mask; };
__device__ __forceinline__ q3k_header_cuda q3k_header_for(const unsigned char *block, unsigned int index) {
    const unsigned char *scales = block + 96;
    unsigned short d_bits = (unsigned short)((unsigned int)block[108] | ((unsigned int)block[109] << 8));
    float d = __half2float(__ushort_as_half(d_bits));
    unsigned int chunk = index / 128u;
    unsigned int rem = index % 128u;
    unsigned int j = rem / 32u;
    unsigned int local32 = rem % 32u;
    q3k_header_cuda header;
    header.scale = d * (float)q3k_unpack_scale(scales, 8u * chunk + 2u * j + (local32 < 16u ? 0u : 1u));
    header.mask = (unsigned char)(1u << (4u * chunk + j));
    return header;
}
__device__ __forceinline__ float q3k_element(const unsigned char *block, unsigned int index) {
    q3k_header_cuda header = q3k_header_for(block, index);
    const unsigned char *qs = block + 32;
    unsigned int chunk = index / 128u;
    unsigned int rem = index % 128u;
    unsigned int j = rem / 32u;
    unsigned int local32 = rem % 32u;
    unsigned char level = (qs[chunk * 32u + local32] >> (2u * j)) & 0x03u;
    float correction = (block[local32] & header.mask) != 0u ? 0.0f : 4.0f;
    return header.scale * ((float)level - correction);
}
"#;

const Q2K_BLOCK_BYTES: usize = proxima_gguf::quant::q2_k::BLOCK_BYTES;
const Q2K_BLOCK_ELEMENTS: usize = proxima_gguf::quant::q2_k::QK_K;
const Q3K_BLOCK_BYTES: usize = proxima_gguf::quant::q3_k::BLOCK_BYTES;
const Q3K_BLOCK_ELEMENTS: usize = proxima_gguf::quant::q3_k::QK_K;

fn kernel_signature(
    target: Target,
    source: &mut String,
    quantized: &[Option<Codec>],
    epilogue_operand_count: usize,
    gather_count: usize,
    entry: &str,
    element_type: &str,
) {
    kernel_signature_with_operand_types(
        target,
        source,
        quantized,
        epilogue_operand_count,
        gather_count,
        entry,
        element_type,
        &[],
    );
}

/// [`kernel_signature`] declaring each plain input in `operand_types[index]` (the scalar its
/// producer wrote) where given; an empty slice declares every plain input in `element_type`.
#[allow(clippy::too_many_arguments)] // one context per argument; a bundle would be a type that only relocates them
fn kernel_signature_with_operand_types(
    target: Target,
    source: &mut String,
    quantized: &[Option<Codec>],
    epilogue_operand_count: usize,
    gather_count: usize,
    entry: &str,
    element_type: &str,
    operand_types: &[&str],
) {
    source.push_str(&format!("extern \"C\" __global__ void {entry}(\n"));
    for (index, &codec) in quantized.iter().enumerate() {
        let binding_type = match codec {
            None => operand_types.get(index).copied().unwrap_or(element_type),
            Some(Codec::Float16) => "__half",
            Some(_) => "unsigned char",
        };
        source.push_str(&format!(
            "    const {binding_type}* __restrict__ in{index},\n"
        ));
    }
    // A [`proxima_tensor::BoundOpKind::Reduce::epilogue_operands`] entry is
    // always a plain, un-gathered, un-packed `element_type` buffer -- the
    // same restriction `crate::msl::kernel_signature`'s own `epi{index}`
    // params carry -- so each gets one flat `__restrict__` pointer,
    // positioned right after the fold's own operands and before anything
    // gather adds.
    for index in 0..epilogue_operand_count {
        source.push_str(&format!(
            "    const {element_type}* __restrict__ epi{index},\n"
        ));
    }
    for slot in 0..gather_count {
        source.push_str(&format!(
            "    const float* __restrict__ gather_idx{slot},\n"
        ));
    }
    source.push_str(&format!("    {element_type}* __restrict__ out,\n"));
    source.push_str("    const Uniforms* __restrict__ u_ptr");
    if gather_count > 0 {
        source.push_str(",\n    unsigned int* __restrict__ fault\n");
    } else {
        source.push('\n');
    }
    source.push_str(") {\n");
    source.push_str("    const Uniforms u = *u_ptr;\n");
    source.push_str(&target.entry_wave_guard());
    source.push_str("    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;\n");
}

fn push_gather_uniform_fields(
    source: &mut String,
    word_c: &str,
    gather_count: usize,
    rank_len: usize,
) {
    if gather_count == 0 {
        return;
    }
    source.push_str(&format!(
        "    {word_c} gather_index_base[{gather_count}];\n"
    ));
    source.push_str(&format!(
        "    {word_c} gather_index_strides[{gather_count}][{rank_len}];\n"
    ));
    source.push_str(&format!(
        "    {word_c} gather_element_stride[{gather_count}];\n"
    ));
    source.push_str(&format!("    {word_c} gather_extent[{gather_count}];\n"));
}

/// Emits the out-of-range check for one just-fetched, not-yet-clamped
/// `fetched{operand_index}`: when it falls outside
/// `[0, u.gather_extent[gather_slot])`, sets that gathered operand's `fault`
/// flag via `atomicExch`. The nonzero payload records the offending signed
/// index (the driver decodes the bits after synchronization), which is
/// required to distinguish malformed index data from a uniform-layout bug.
/// Multiple concurrent faults are diagnostic-only: any one recorded index is
/// sufficient to prove the bounds violation, while the zero sentinel means
/// no lane reported a fault.
fn push_gather_fault_check(
    source: &mut String,
    operand_index: usize,
    gather_slot: usize,
    indent: &str,
) {
    source.push_str(&format!(
        "{indent}if (fetched{operand_index} < 0 || fetched{operand_index} >= u.gather_extent[{gather_slot}]) {{\n"
    ));
    source.push_str(&format!(
        "{indent}    atomicExch(&fault[{gather_slot}], (unsigned int)fetched{operand_index});\n"
    ));
    source.push_str(&format!("{indent}}}\n"));
}

fn push_gather_fetch(
    source: &mut String,
    operand_index: usize,
    gather_slot: usize,
    rank: usize,
    coord_var: &str,
    offset_var: &str,
) {
    source.push_str(&format!(
        "    long long gather_off{operand_index} = u.gather_index_base[{gather_slot}];\n"
    ));
    for dim in 0..rank {
        source.push_str(&format!(
            "    gather_off{operand_index} += {coord_var}[{dim}] * u.gather_index_strides[{gather_slot}][{dim}];\n"
        ));
    }
    source.push_str(&format!(
        "    long long fetched{operand_index} = (long long)gather_idx{gather_slot}[gather_off{operand_index}];\n"
    ));
    push_gather_fault_check(source, operand_index, gather_slot, "    ");
    source.push_str(&format!(
        "    fetched{operand_index} = max((long long)0, min(fetched{operand_index}, u.gather_extent[{gather_slot}] - 1));\n"
    ));
    source.push_str(&format!(
        "    {offset_var} += fetched{operand_index} * u.gather_element_stride[{gather_slot}];\n"
    ));
}

/// Once-per-output gather fetch for a reduction-invariant gathered operand:
/// every lane loads the same index (one broadcast transaction), lane 0 alone
/// records a fault, and the element offset is kept as `gather_base{index}`
/// for the lane loop to add. Mirrors `push_cooperative_gather_fetch` in MSL.
fn push_hoisted_gather_fetch(
    source: &mut String,
    operand_index: usize,
    gather_slot: usize,
    rank: usize,
) {
    source.push_str(&format!(
        "    long long gather_off{operand_index} = u.gather_index_base[{gather_slot}];\n"
    ));
    for dim in 0..rank {
        source.push_str(&format!(
            "    gather_off{operand_index} += full_coord[{dim}] * u.gather_index_strides[{gather_slot}][{dim}];\n"
        ));
    }
    source.push_str(&format!(
        "    long long fetched{operand_index} = (long long)gather_idx{gather_slot}[gather_off{operand_index}];\n"
    ));
    source.push_str("    if (lane == 0u && u.reduction_total > 0) {\n");
    push_gather_fault_check(source, operand_index, gather_slot, "        ");
    source.push_str("    }\n");
    source.push_str(&format!(
        "    fetched{operand_index} = max((long long)0, min(fetched{operand_index}, u.gather_extent[{gather_slot}] - 1));\n"
    ));
    source.push_str(&format!(
        "    long long gather_base{operand_index} = fetched{operand_index} * u.gather_element_stride[{gather_slot}];\n"
    ));
}

/// Adds the hoisted gather base to a gathered operand's element offset, so
/// the lane loop reads the selected row. Ungathered operands emit nothing.
fn push_gather_base_add(source: &mut String, resolved: &BoundOp, index: usize, indent: &str) {
    if resolved.operands()[index].2.is_some() {
        source.push_str(&format!("{indent}off{index} += gather_base{index};\n"));
    }
}

fn packed_level_operand(codec: Codec) -> Option<(proxima_numeric::LevelFormat, String)> {
    use proxima_numeric::{LevelGeometry, LevelTable};

    let Codec::Levels(format) = codec else {
        return None;
    };
    let LevelGeometry::Packed(layout) = format.geometry else {
        return None;
    };
    if layout.sub.is_none()
        || !matches!(format.levels, LevelTable::Explicit(_) | LevelTable::SignedGrid { sign_table: None, .. })
    {
        return None;
    }
    Some((format, format!("{}_element", codec.name()?)))
}

fn push_packed_levels(
    target: Target,
    source: &mut String,
    quantized: &[Option<Codec>],
    node: NodeId,
) -> Result<(), EmitError> {
    let dialect = Cuda { target };
    for (format, name) in quantized.iter().copied().flatten().filter_map(packed_level_operand) {
        if source.contains(&name) {
            continue;
        }
        let helper = crate::render::level_element(&dialect, &format, &name)
            .ok_or(EmitError::CudaUnsupportedCodec { node })?;
        source.push_str(&helper);
    }
    Ok(())
}

/// How operand `index` is READ, given the element-offset expression the
/// caller already computed — the CUDA counterpart of
/// `crate::msl::operand_read`, same per-element-only scope (no row-blocked
/// header amortization; see the module doc).
fn operand_read(
    node: NodeId,
    index: usize,
    offset: &str,
    codec: Option<Codec>,
) -> Result<String, EmitError> {
    match codec {
        None => Ok(format!("in{index}[{offset}]")),
        Some(Codec::Q2K) => Ok(format!(
            "q2k_element(in{index} + ({offset} / {Q2K_BLOCK_ELEMENTS}) * {Q2K_BLOCK_BYTES}, (unsigned int)({offset} % {Q2K_BLOCK_ELEMENTS}))"
        )),
        Some(Codec::Q3K) => Ok(format!(
            "q3k_element(in{index} + ({offset} / {Q3K_BLOCK_ELEMENTS}) * {Q3K_BLOCK_BYTES}, (unsigned int)({offset} % {Q3K_BLOCK_ELEMENTS}))"
        )),
        Some(Codec::Q4K) => Ok(format!(
            "q4k_element(in{index} + ({offset} / {Q4K_BLOCK_ELEMENTS}) * {Q4K_BLOCK_BYTES}, (unsigned int)({offset} % {Q4K_BLOCK_ELEMENTS}))"
        )),
        Some(Codec::Q5K) => Ok(format!(
            "q5k_element(in{index} + ({offset} / {Q4K_BLOCK_ELEMENTS}) * {Q5K_BLOCK_BYTES}, (unsigned int)({offset} % {Q4K_BLOCK_ELEMENTS}))"
        )),
        Some(Codec::Q6K) => Ok(format!(
            "q6k_element(in{index} + ({offset} / {Q4K_BLOCK_ELEMENTS}) * {Q6K_BLOCK_BYTES}, (unsigned int)({offset} % {Q4K_BLOCK_ELEMENTS}))"
        )),
        Some(Codec::Q8_0) => Ok(format!(
            "q8_0_element(in{index} + ({offset} / {Q8_0_BLOCK_ELEMENTS}) * {Q8_0_BLOCK_BYTES}, (unsigned int)({offset} % {Q8_0_BLOCK_ELEMENTS}))"
        )),
        Some(Codec::Q4_0) => Ok(format!(
            "q4_0_element(in{index} + ({offset} / {Q4_0_BLOCK_ELEMENTS}) * {Q4_0_BLOCK_BYTES}, (unsigned int)({offset} % {Q4_0_BLOCK_ELEMENTS}))"
        )),
        Some(Codec::Q5_0) => Ok(format!(
            "q5_0_element(in{index} + ({offset} / {Q5_0_BLOCK_ELEMENTS}) * {Q5_0_BLOCK_BYTES}, (unsigned int)({offset} % {Q5_0_BLOCK_ELEMENTS}))"
        )),
        Some(Codec::Q1_0) => Ok(format!(
            "q1_0_element(in{index} + ({offset} / {Q1_0_BLOCK_ELEMENTS}) * {Q1_0_BLOCK_BYTES}, (unsigned int)({offset} % {Q1_0_BLOCK_ELEMENTS}))"
        )),
        Some(Codec::Q2_0) => Ok(format!(
            "q2_0_element(in{index} + ({offset} / {Q2_0_BLOCK_ELEMENTS}) * {Q2_0_BLOCK_BYTES}, (unsigned int)({offset} % {Q2_0_BLOCK_ELEMENTS}))"
        )),
        Some(Codec::Pq2_0) => Ok(format!(
            "q2_0_element(in{index} + ({offset} / {PQ2_0_BLOCK_ELEMENTS}) * {PQ2_0_BLOCK_BYTES}, (unsigned int)({offset} % {PQ2_0_BLOCK_ELEMENTS}))"
        )),
        Some(Codec::Ptq1_0) => Ok(format!(
            "ptq1_0_element(in{index} + ({offset} / {PTQ1_0_BLOCK_ELEMENTS}) * {PTQ1_0_BLOCK_BYTES}, (unsigned int)({offset} % {PTQ1_0_BLOCK_ELEMENTS}))"
        )),
        // `__half` converts implicitly to `float` in CUDA C++, the same
        // "already a valid narrow-float buffer" shape MSL's `half` takes.
        Some(Codec::Float16) => Ok(format!("in{index}[{offset}]")),
        Some(Codec::BFloat16) => Ok(format!(
            "bf16_element(in{index} + ({offset} / {BFLOAT16_BLOCK_ELEMENTS}) * {BFLOAT16_BLOCK_BYTES}, (unsigned int)({offset} % {BFLOAT16_BLOCK_ELEMENTS}))"
        )),
        Some(codec) if packed_level_operand(codec).is_some() => {
            let (_, name) = packed_level_operand(codec).ok_or(EmitError::CudaUnsupportedCodec { node })?;
            let elements = codec.elements_per_block();
            let bytes = codec.bytes_per_block();
            Ok(format!(
                "{name}(in{index} + ({offset} / {elements}) * {bytes}, (unsigned int)({offset} % {elements}))"
            ))
        }
        // a future codec must choose here; no silent raw read of packed bytes
        Some(
            Codec::Q5_1
            | Codec::Q4_1
            | Codec::Q8_1
            | Codec::Q8_1Grouped
            | Codec::Q8K
            | Codec::Iq1S
            | Codec::Iq1M
            | Codec::Iq2Xxs
            | Codec::Iq2Xs
            | Codec::Iq2S
            | Codec::Iq3Xxs
            | Codec::Iq4Nl
            | Codec::Tq10
            | Codec::Tq20
            | Codec::Mxfp4
            | Codec::Nvfp4
            | Codec::BFloat8
            | Codec::Bf8E5M2
            | Codec::Bf4E2M1
            | Codec::Fp6E3M2,
        ) => Err(EmitError::CudaUnsupportedCodec { node }),
        // the list above is the whole wire set as of this commit; a format added later lands
        // here rather than being read as raw bytes, and `omega::msl` makes the same choice
        _ => Err(EmitError::CudaUnsupportedCodec { node }),
    }
}

/// The device scalar each plain operand's buffer holds: the token of the dtype
/// `operand_dtypes` records for its producing node, the op's own dtype when none is recorded.
/// Elementwise and routed packed reductions can read mixed-dtype plain operands.
fn plain_operand_types(
    target: Target,
    resolved: &BoundOp,
    quantized: &[Option<Codec>],
    operand_dtypes: &OperandDtypes,
) -> Result<Vec<&'static str>, EmitError> {
    if !matches!(resolved.kind, BoundOpKind::Elementwise { .. })
        && crate::bind_plan::routed_product_activation(resolved, |slot| quantized[slot].is_some()).is_none()
    {
        return Ok(Vec::new());
    }
    resolved
        .operands()
        .iter()
        .map(|(node, _, _)| {
            type_token(
                target,
                *node,
                operand_dtype(operand_dtypes, *node, resolved.dtype),
            )
        })
        .collect()
}

/// An entry-name suffix naming every plain operand buffer that is not the op's own scalar, so two
/// kernels that read the same node ids in different scalars never share a compiled module.
fn operand_type_suffix(
    target: Target,
    resolved: &BoundOp,
    quantized: &[Option<Codec>],
    operand_types: &[&'static str],
) -> Result<String, EmitError> {
    if operand_types.is_empty() {
        return Ok(String::new());
    }
    let element_type = type_token(target, resolved.node, resolved.dtype)?;
    let mixed = operand_types
        .iter()
        .zip(quantized)
        .any(|(token, codec)| codec.is_none() && *token != element_type);
    if !mixed {
        return Ok(String::new());
    }
    let tokens: Vec<&str> = operand_types
        .iter()
        .map(|token| token.trim_start_matches('_'))
        .collect();
    Ok(format!("_rd_{}", tokens.join("_")))
}

fn render_elementwise(
    target: Target,
    resolved: &BoundOp,
    entry: &str,
    quantized: &[Option<Codec>],
    operand_types: &[&'static str],
) -> Result<String, EmitError> {
    let word_c = word_c(&target)?;
    let rank = resolved.extents.len();
    let rank_len = rank.max(1);
    let operand_count = resolved.operands().len();
    let gather_count = gather_count(resolved);
    let gather_slots = gather_slots(resolved);
    let element_type = type_token(target, resolved.node, resolved.dtype)?;

    let mut source = String::new();
    preamble(target, &mut source, element_type);
    push_packed_levels(target, &mut source, quantized, resolved.node)?;

    source.push_str("struct Uniforms {\n");
    source.push_str(&format!("    {word_c} total_elements;\n"));
    source.push_str(&format!("    {word_c} extents[{rank_len}];\n"));
    source.push_str(&format!("    {word_c} operand_base[{operand_count}];\n"));
    source.push_str(&format!(
        "    {word_c} operand_strides[{operand_count}][{rank_len}];\n"
    ));
    push_gather_uniform_fields(&mut source, word_c, gather_count, rank_len);
    source.push_str("};\n\n");

    kernel_signature_with_operand_types(
        target,
        &mut source,
        quantized,
        0,
        gather_count,
        entry,
        element_type,
        operand_types,
    );
    source.push_str("    if (gid >= u.total_elements) { return; }\n");

    if rank > 0 {
        source.push_str(&format!("    long long coord[{rank_len}];\n"));
        source.push_str("    long long remaining = gid;\n");
        for dim in (0..rank).rev() {
            source.push_str(&format!(
                "    coord[{dim}] = remaining % u.extents[{dim}]; remaining /= u.extents[{dim}];\n"
            ));
        }
    }

    for (index, gather_slot) in gather_slots.iter().enumerate() {
        source.push_str(&format!(
            "    long long off{index} = u.operand_base[{index}];\n"
        ));
        for dim in 0..rank {
            source.push_str(&format!(
                "    off{index} += coord[{dim}] * u.operand_strides[{index}][{dim}];\n"
            ));
        }
        if let Some(slot) = gather_slot {
            push_gather_fetch(
                &mut source,
                index,
                *slot,
                rank,
                "coord",
                &format!("off{index}"),
            );
        }
    }

    source.push_str(&format!(
        "    {element_type} scratch[{}];\n",
        operand_count.max(1)
    ));
    for (index, &codec) in quantized.iter().enumerate() {
        let read = operand_read(resolved.node, index, &format!("off{index}"), codec)?;
        let read = match operand_types.get(index) {
            Some(token) if codec.is_none() && *token != element_type => {
                format!("({element_type}){read}")
            }
            _ => read,
        };
        source.push_str(&format!("    scratch[{index}] = {read};\n"));
    }

    let result = push_body_steps(&mut source, resolved.element_body(), "    ", element_type);
    source.push_str(&format!("    out[gid] = {result};\n"));
    source.push_str("}\n");
    Ok(source)
}

#[allow(clippy::too_many_arguments)]
/// Emit the packed weight address used by the CPU quantized-matmul lowering.
/// A quantized reduce's weight operand is a contiguous row-major `[rows, k]`
/// slab even when its logical graph layout is a transposed/interleaved view.
/// Using the logical layout offset directly would turn a stride such as
/// `[0, 64, 1, 128]` into a packed address and read only every fourth Q8_0
/// block. The CPU path first flattens the varying output axes into a row;
/// CUDA must use the same physical contract.
fn push_packed_matmul_offset(
    source: &mut String,
    index: usize,
    layout: &Layout,
    output_axes: &[u16],
    resolved: &BoundOp,
    indent: &str,
) {
    #[cfg(feature = "std")]
    if std::env::var_os("PROXIMA_CUDA_LOGICAL_PACKED_ADDRESS").is_some() {
        source.push_str(&format!(
            "{indent}long long off{index} = u.operand_base[{index}];\n"
        ));
        for dim in 0..resolved.extents.len() {
            source.push_str(&format!(
                "{indent}off{index} += full_coord[{dim}] * u.operand_strides[{index}][{dim}];\n"
            ));
        }
        return;
    }
    source.push_str(&format!("{indent}long long packed_row{index} = 0;\n"));
    for axis in output_axes {
        let axis_usize = *axis as usize;
        if layout.stride(*axis) != 0 {
            source.push_str(&format!(
                "{indent}packed_row{index} = packed_row{index} * {} + full_coord[{axis_usize}];\n",
                resolved.extents[axis_usize]
            ));
        }
    }
    source.push_str(&format!(
        "{indent}long long off{index} = u.operand_base[{index}] + packed_row{index} * u.reduction_total + {};\n",
        packed_reduction_term(index, layout, output_axes, resolved)
    ));
}

/// The packed row's in-row element offset. A weight whose reduction axes nest in the
/// iteration order reads the flat reduction index `r`; one whose checkpoint nests them
/// differently (`ssm_out`'s head axes) reads through its native strides, which
/// `correct_packed_matmul_layouts` derived from the declared layout.
fn packed_reduction_term(
    index: usize,
    layout: &Layout,
    output_axes: &[u16],
    resolved: &BoundOp,
) -> String {
    if packed_reduction_in_order(layout, output_axes, resolved) {
        return String::from("r");
    }
    packed_reduction_axes(layout, output_axes, resolved)
        .iter()
        .map(|axis| format!("full_coord[{axis}] * u.operand_strides[{index}][{axis}]"))
        .collect::<Vec<String>>()
        .join(" + ")
}

fn packed_reduction_axes(layout: &Layout, output_axes: &[u16], resolved: &BoundOp) -> Vec<usize> {
    (0..resolved.extents.len())
        .filter(|axis| !output_axes.contains(&(*axis as u16)) && layout.stride(*axis as u16) != 0)
        .collect()
}

fn packed_reduction_in_order(layout: &Layout, output_axes: &[u16], resolved: &BoundOp) -> bool {
    let mut expected = 1i64;
    packed_reduction_axes(layout, output_axes, resolved)
        .iter()
        .rev()
        .all(|axis| {
            let matches = layout.stride(*axis as u16) == expected;
            expected *= resolved.extents[*axis] as i64;
            matches
        })
}

/// Whether every packed operand's row holds the reduction in flat iteration order, the
/// contract every body that addresses a packed weight as `row + r` (chunked decode,
/// row tiles, staged int8 dots, tensor-core tiles) relies on.
fn flat_packed_rows(resolved: &BoundOp, quantized: &[Option<Codec>]) -> bool {
    let BoundOpKind::Reduce { output_axes, .. } = &resolved.kind else {
        return false;
    };
    !logical_packed_address()
        && quantized
            .iter()
            .zip(resolved.operands())
            .filter(|(codec, _)| codec.is_some())
            .all(|(_, (_, layout, _))| packed_reduction_in_order(layout, output_axes, resolved))
}

// mirrors `crate::msl::elementwise_reduce_core::push_serial_reduce_body`'s
// own identical allow: one CUDA C reduce body needs every one of the
// fold's axis/rank/operand facts in scope at once, and this crate's other
// renderer already carries the same shape rather than a param-bundling
// struct for read-only rendering inputs.
#[allow(
    clippy::too_many_arguments,
    reason = "the parameters mirror the Metal twin's renderer inputs field for field, and bundling them into a struct would only relocate the count"
)]
fn push_serial_reduce_body(
    source: &mut String,
    resolved: &BoundOp,
    reduce_op: ScalarOp,
    init: ReduceInit,
    output_axes: &[u16],
    reduce_dims: &[u16],
    rank: usize,
    rank_len: usize,
    output_rank: usize,
    output_rank_len: usize,
    reduce_rank: usize,
    reduce_rank_len: usize,
    operand_count: usize,
    gather_slots: &[Option<usize>],
    quantized: &[Option<Codec>],
    element_type: &str,
    epilogue_body: &ComposedBody,
    epilogue_operands: &[(NodeId, Layout, Option<Lookup>)],
    is_broadcast_epilogue: bool,
) -> Result<(), EmitError> {
    source.push_str("    if (gid >= u.output_total) { return; }\n");

    source.push_str(&format!("    long long full_coord[{rank_len}];\n"));
    for dim in 0..rank {
        source.push_str(&format!("    full_coord[{dim}] = 0;\n"));
    }

    if output_rank > 0 {
        source.push_str(&format!("    long long output_coord[{output_rank_len}];\n"));
        source.push_str("    long long remaining = gid;\n");
        for index in (0..output_rank).rev() {
            source.push_str(&format!(
                "    output_coord[{index}] = remaining % u.output_extents[{index}]; \
                 remaining /= u.output_extents[{index}];\n"
            ));
        }
        if is_broadcast_epilogue {
            for dim in 0..rank {
                source.push_str(&format!("    full_coord[{dim}] = output_coord[{dim}];\n"));
            }
        } else {
            for (index, dim) in output_axes.iter().enumerate() {
                source.push_str(&format!("    full_coord[{dim}] = output_coord[{index}];\n"));
            }
        }
    }

    let (init_expr, seeded_init) = fold_init_tokens(init);
    source.push_str(&format!("    {element_type} accumulator = {init_expr};\n"));
    source.push_str(&format!("    bool seeded = {seeded_init};\n"));

    source.push_str("    for (long long r = 0; r < u.reduction_total; r++) {\n");
    if reduce_rank > 0 {
        source.push_str(&format!(
            "        long long reduction_coord[{reduce_rank_len}];\n"
        ));
        source.push_str("        long long remaining_r = r;\n");
        for index in (0..reduce_rank).rev() {
            source.push_str(&format!(
                "        reduction_coord[{index}] = remaining_r % u.reduction_extents[{index}]; \
                 remaining_r /= u.reduction_extents[{index}];\n"
            ));
        }
        for (index, dim) in reduce_dims.iter().enumerate() {
            source.push_str(&format!(
                "        full_coord[{dim}] = reduction_coord[{index}];\n"
            ));
        }
    }

    for (index, gather_slot) in gather_slots.iter().enumerate() {
        if let Some(codec) = quantized[index] {
            let (_, layout, _) = &resolved.operands()[index];
            push_packed_matmul_offset(source, index, layout, output_axes, resolved, "        ");
            let _ = codec;
        } else {
            source.push_str(&format!(
                "        long long off{index} = u.operand_base[{index}];\n"
            ));
            for dim in 0..rank {
                source.push_str(&format!(
                    "        off{index} += full_coord[{dim}] * u.operand_strides[{index}][{dim}];\n"
                ));
            }
        }
        if let Some(slot) = gather_slot {
            push_gather_fetch(
                source,
                index,
                *slot,
                rank,
                "full_coord",
                &format!("off{index}"),
            );
        }
    }
    source.push_str(&format!(
        "        {element_type} scratch[{}];\n",
        operand_count.max(1)
    ));
    for (index, &codec) in quantized.iter().enumerate() {
        source.push_str(&format!(
            "        scratch[{index}] = {};\n",
            operand_read(resolved.node, index, &format!("off{index}"), codec)?
        ));
    }
    let value_expr = push_body_steps(source, resolved.element_body(), "        ", element_type);
    source.push_str(&format!("        {element_type} value = {value_expr};\n"));
    let combine_expr = scalar_op_expr(reduce_op, &["accumulator", "value"]);
    source.push_str(&format!(
        "        accumulator = seeded ? {combine_expr} : value;\n"
    ));
    source.push_str("        seeded = true;\n");
    source.push_str("    }\n");

    if is_broadcast_epilogue {
        // The reduction produces one value per output coordinate, while the
        // broadcast epilogue must write that value over every reduced axis.
        // Rebuild each full coordinate after the fold; the fold loop leaves
        // `full_coord` at its final reduction coordinate.
        source.push_str("    long long broadcast_full_coord[");
        source.push_str(&format!("{rank_len}];\n"));
        for dim in 0..rank {
            source.push_str(&format!(
                "    broadcast_full_coord[{dim}] = output_coord[{dim}];\n"
            ));
        }
        source.push_str(
            "    for (long long broadcast_r = 0; broadcast_r < u.reduction_total; broadcast_r++) {\n",
        );
        if reduce_rank > 0 {
            source.push_str("        long long broadcast_remaining = broadcast_r;\n");
            for index in (0..reduce_rank).rev() {
                source.push_str(&format!(
                    "        long long broadcast_coord_{index} = broadcast_remaining % u.reduction_extents[{index}]; broadcast_remaining /= u.reduction_extents[{index}];\n"
                ));
            }
            for (index, dim) in reduce_dims.iter().enumerate() {
                source.push_str(&format!(
                    "        broadcast_full_coord[{dim}] = broadcast_coord_{index};\n"
                ));
            }
        }
        source.push_str("        long long broadcast_out_offset = u.out_base;\n");
        for dim in 0..rank {
            source.push_str(&format!(
                "        broadcast_out_offset += broadcast_full_coord[{dim}] * u.broadcast_out_strides[{dim}];\n"
            ));
        }
        push_reduce_epilogue_write(
            source,
            epilogue_body,
            epilogue_operands,
            rank,
            element_type,
            "        ",
            |dim| format!("broadcast_full_coord[{dim}]"),
            "accumulator",
            "broadcast_out_offset",
        );
        source.push_str("    }\n");
        return Ok(());
    }
    source.push_str("    long long out_offset = u.out_base;\n");
    for dim in 0..rank {
        source.push_str(&format!(
            "    out_offset += full_coord[{dim}] * u.out_strides[{dim}];\n"
        ));
    }
    push_reduce_epilogue_write(
        source,
        epilogue_body,
        epilogue_operands,
        output_rank,
        element_type,
        "    ",
        |dim| {
            if output_rank > 0 {
                format!("output_coord[{dim}]")
            } else {
                "0".to_string()
            }
        },
        "accumulator",
        "out_offset",
    );
    Ok(())
}

fn logical_packed_address() -> bool {
    #[cfg(feature = "std")]
    {
        std::env::var_os("PROXIMA_CUDA_LOGICAL_PACKED_ADDRESS").is_some()
    }
    #[cfg(not(feature = "std"))]
    {
        false
    }
}

fn push_reduction_coord_decompose(
    source: &mut String,
    from: &str,
    reduce_rank: usize,
    reduce_rank_len: usize,
    indent: &str,
) {
    source.push_str(&format!(
        "{indent}long long reduction_coord[{reduce_rank_len}];\n"
    ));
    if reduce_rank == 1 {
        source.push_str(&format!("{indent}reduction_coord[0] = {from};\n"));
        return;
    }
    source.push_str(&format!("{indent}long long remaining_r = {from};\n"));
    for index in (0..reduce_rank).rev() {
        source.push_str(&format!(
            "{indent}reduction_coord[{index}] = remaining_r % u.reduction_extents[{index}]; \
             remaining_r /= u.reduction_extents[{index}];\n"
        ));
    }
}

fn push_reduction_coord_carry(source: &mut String, reduce_rank: usize) {
    source.push_str("            reduction_coord[");
    source.push_str(&format!("{}]++;\n", reduce_rank - 1));
    for index in (1..reduce_rank).rev() {
        source.push_str(&format!(
            "            if (reduction_coord[{index}] == u.reduction_extents[{index}]) {{ \
             reduction_coord[{index}] = 0; reduction_coord[{}]++; }}\n",
            index - 1
        ));
    }
}

/// A packed codec whose device helpers decode eight consecutive elements at
/// once (`<name>_chunk8`), bit-identical to eight `<name>_element` calls.
#[derive(Debug, Clone, Copy)]
struct ChunkCodec {
    name: &'static str,
    block_elements: usize,
    block_bytes: usize,
}

fn chunk_codec(codec: Codec) -> Option<ChunkCodec> {
    let (name, block_elements, block_bytes) = match codec {
        Codec::Q4_0 => ("q4_0", Q4_0_BLOCK_ELEMENTS, Q4_0_BLOCK_BYTES),
        Codec::Q8_0 => ("q8_0", Q8_0_BLOCK_ELEMENTS, Q8_0_BLOCK_BYTES),
        Codec::Q6K => ("q6k", Q4K_BLOCK_ELEMENTS, Q6K_BLOCK_BYTES),
        Codec::Q4K => ("q4k", Q4K_BLOCK_ELEMENTS, Q4K_BLOCK_BYTES),
        Codec::Q1_0 => ("q1_0", Q1_0_BLOCK_ELEMENTS, Q1_0_BLOCK_BYTES),
        Codec::Q2_0 => ("q2_0", Q2_0_BLOCK_ELEMENTS, Q2_0_BLOCK_BYTES),
        Codec::Pq2_0 => ("q2_0", PQ2_0_BLOCK_ELEMENTS, PQ2_0_BLOCK_BYTES),
        _ => return None,
    };
    Some(ChunkCodec {
        name,
        block_elements,
        block_bytes,
    })
}

fn chunk_slots(quantized: &[Option<Codec>]) -> Vec<(usize, ChunkCodec)> {
    quantized
        .iter()
        .enumerate()
        .filter_map(|(index, codec)| Some((index, chunk_codec((*codec)?)?)))
        .collect()
}

fn push_chunk_decode(source: &mut String, index: usize, spec: ChunkCodec) {
    let ChunkCodec {
        name,
        block_elements,
        block_bytes,
    } = spec;
    source.push_str(&format!("        float {name}_chunk{index}[8];\n"));
    source.push_str(&format!(
        "        if ((off{index} & 7) == 0 && chunk + 8 <= u.reduction_total) {{\n\
         \x20           {name}_chunk8(in{index} + (off{index} / {block_elements}) * {block_bytes}, \
         (unsigned int)(off{index} % {block_elements}), {name}_chunk{index});\n\
         \x20       }} else {{\n\
         \x20           for (int slot = 0; slot < 8 && chunk + slot < u.reduction_total; slot++) {{\n\
         \x20               long long element = off{index} + slot;\n\
         \x20               {name}_chunk{index}[slot] = {name}_element(in{index} + (element / {block_elements}) * {block_bytes}, \
         (unsigned int)(element % {block_elements}));\n\
         \x20           }}\n\
         \x20       }}\n"
    ));
}

fn push_packed_row_base(
    source: &mut String,
    index: usize,
    layout: &Layout,
    output_axes: &[u16],
    resolved: &BoundOp,
) {
    source.push_str(&format!("    long long packed_row{index} = 0;\n"));
    for axis in output_axes {
        let axis_usize = *axis as usize;
        if layout.stride(*axis) != 0 {
            source.push_str(&format!(
                "    packed_row{index} = packed_row{index} * {} + full_coord[{axis_usize}];\n",
                resolved.extents[axis_usize]
            ));
        }
    }
    let gather_term = if resolved.operands()[index].2.is_some() {
        format!(" + gather_base{index}")
    } else {
        String::new()
    };
    source.push_str(&format!(
        "    const long long row{index} = u.operand_base[{index}] + packed_row{index} * u.reduction_total{gather_term};\n"
    ));
}

/// Whether the lean chunk loop can serve this reduce's gathered operands: none, or
/// exactly one that is packed, chunk-decodable and constant along the reduction, so
/// the hoisted `gather_base` folds into the hoisted row base (one expert slab per
/// output row, as a stacked MoE product reads it).
fn lean_gather_admissible(resolved: &BoundOp, quantized: &[Option<Codec>]) -> bool {
    let BoundOpKind::Reduce { output_axes, .. } = &resolved.kind else {
        return false;
    };
    let gathered: Vec<usize> = gather_slots(resolved)
        .into_iter()
        .enumerate()
        .filter_map(|(index, slot)| slot.map(|_| index))
        .collect();
    match gathered.as_slice() {
        [] => true,
        [index] => {
            chunk_slots(quantized).iter().any(|(slot, _)| slot == index)
                && gather_is_reduction_invariant(resolved, output_axes)
        }
        _ => false,
    }
}

/// Whether the cooperative body emits the lean loop over a gathered operand; the
/// entry name carries a token for it so a module compiled from the per-chunk
/// `gather_base` form is never served for this text.
fn lean_gathered_reduce(resolved: &BoundOp, quantized: &[Option<Codec>]) -> bool {
    let BoundOpKind::Reduce { output_axes, .. } = &resolved.kind else {
        return false;
    };
    gather_count(resolved) == 1
        && quantized.iter().any(Option::is_some)
        && !reduction_dims(resolved, output_axes).is_empty()
        && flat_packed_rows(resolved, quantized)
        && lean_gather_admissible(resolved, quantized)
}

fn push_plain_row_base(source: &mut String, index: usize, rank: usize, reduce_dim: u16) {
    source.push_str(&format!(
        "    long long lane_base{index} = u.operand_base[{index}];\n"
    ));
    for dim in 0..rank {
        source.push_str(&format!(
            "    lane_base{index} += full_coord[{dim}] * u.operand_strides[{index}][{dim}];\n"
        ));
    }
    source.push_str(&format!(
        "    const long long lane_step{index} = u.operand_strides[{index}][{reduce_dim}];\n"
    ));
}

const LEAN_UNROLL: usize = 4;

/// Whether the flat reduction index walks every plain operand with one stride:
/// outer reduction strides must equal the inner stride times the inner extent.
fn contiguity_guard(quantized: &[Option<Codec>], reduce_dims: &[u16]) -> String {
    let mut conditions: Vec<String> = Vec::new();
    for (index, codec) in quantized.iter().enumerate() {
        if codec.is_some() {
            continue;
        }
        for (slot, pair) in reduce_dims.windows(2).enumerate() {
            conditions.push(format!(
                "u.operand_strides[{index}][{}] == u.operand_strides[{index}][{}] * u.reduction_extents[{}]",
                pair[0],
                pair[1],
                slot + 1
            ));
        }
    }
    if conditions.is_empty() {
        conditions.push("true".to_string());
    }
    format!(
        "    const bool contiguous = {};\n    if (contiguous) {{\n",
        conditions.join(" && ")
    )
}

/// One lane's share of a rank-1 packed reduction. Every lane walks eight-element
/// chunks `WARP_SIZE * 8` apart, in the same order as the generic loop, so the
/// accumulation order (and therefore every bit of the sum) matches it; the
/// differences are that per-row address terms are hoisted out of the loop and
/// that `LEAN_UNROLL` chunks are loaded before any is folded, so the loads of
/// consecutive chunks overlap instead of each waiting on the previous fold.
#[allow(clippy::too_many_arguments)]
fn push_lean_chunk_loops(
    target: Target,
    source: &mut String,
    resolved: &BoundOp,
    reduce_op: ScalarOp,
    output_axes: &[u16],
    rank: usize,
    reduce_dim: u16,
    quantized: &[Option<Codec>],
    chunk_slots: &[(usize, ChunkCodec)],
    element_type: &str,
) -> Result<(), EmitError> {
    let span = target.wave as usize * 8;
    for (index, &codec) in quantized.iter().enumerate() {
        if codec.is_some() {
            let (_, layout, _) = &resolved.operands()[index];
            push_packed_row_base(source, index, layout, output_axes, resolved);
        } else {
            push_plain_row_base(source, index, rank, reduce_dim);
        }
    }
    source.push_str("    long long start = 0;\n");
    let word_class =
        device_scalar(resolved.dtype).is_some_and(|scalar| scalar.class == DeviceClass::Word);
    let plain_vectors: Vec<usize> = if word_class {
        quantized
            .iter()
            .enumerate()
            .filter(|(_, codec)| codec.is_none())
            .map(|(index, _)| index)
            .collect()
    } else {
        Vec::new()
    };
    if !chunk_slots.is_empty() {
        let aligned = chunk_slots
            .iter()
            .map(|(index, _)| format!("((row{index} & 7) == 0)"))
            .chain(
                plain_vectors
                    .iter()
                    .map(|index| format!("((lane_base{index} & 3) == 0 && lane_step{index} == 1)")),
            )
            .collect::<Vec<_>>()
            .join(" && ");
        source.push_str(&format!("    if ({aligned}) {{\n"));
        source.push_str(&format!(
            "        for (; start + {} <= u.reduction_total; start += {}) {{\n",
            LEAN_UNROLL * span,
            LEAN_UNROLL * span
        ));
        for step in 0..LEAN_UNROLL {
            source.push_str(&format!(
                "            const long long chunk{step} = start + {} + (long long)lane * 8;\n",
                step * span
            ));
            for &(index, spec) in chunk_slots {
                let ChunkCodec {
                    name,
                    block_elements,
                    block_bytes,
                } = spec;
                source.push_str(&format!(
                    "            const long long off{index}_{step} = row{index} + chunk{step};\n\
                     \x20           float {name}_chunk{index}_{step}[8];\n\
                     \x20           {name}_chunk8(in{index} + (off{index}_{step} / {block_elements}) * {block_bytes}, \
                     (unsigned int)(off{index}_{step} % {block_elements}), {name}_chunk{index}_{step});\n"
                ));
            }
            for index in &plain_vectors {
                source.push_str(&format!(
                    "            float plain_chunk{index}_{step}[8];\n\
                     \x20           {{\n\
                     \x20               const float4 low = __ldg((const float4 *)(in{index} + lane_base{index} + chunk{step}));\n\
                     \x20               const float4 high = __ldg((const float4 *)(in{index} + lane_base{index} + chunk{step} + 4));\n\
                     \x20               plain_chunk{index}_{step}[0] = low.x; plain_chunk{index}_{step}[1] = low.y;\n\
                     \x20               plain_chunk{index}_{step}[2] = low.z; plain_chunk{index}_{step}[3] = low.w;\n\
                     \x20               plain_chunk{index}_{step}[4] = high.x; plain_chunk{index}_{step}[5] = high.y;\n\
                     \x20               plain_chunk{index}_{step}[6] = high.z; plain_chunk{index}_{step}[7] = high.w;\n\
                     \x20           }}\n"
                ));
            }
        }
        for step in 0..LEAN_UNROLL {
            source.push_str("            {\n");
            source.push_str("                #pragma unroll\n");
            source.push_str("                for (int inner = 0; inner < 8; inner++) {\n");
            push_lean_fold(
                source,
                resolved,
                reduce_op,
                quantized,
                chunk_slots,
                element_type,
                &format!("chunk{step}"),
                &format!("_{step}"),
                &plain_vectors,
            )?;
            source.push_str("                }\n            }\n");
        }
        source.push_str("        }\n    }\n");
    }
    source.push_str(&format!(
        "    for (long long chunk = start + (long long)lane * 8; chunk < u.reduction_total; chunk += {span}) {{\n"
    ));
    if !chunk_slots.is_empty() {
        source.push_str("        long long r = chunk;\n");
    }
    for &(index, spec) in chunk_slots {
        source.push_str(&format!("        long long off{index} = row{index} + r;\n"));
        push_chunk_decode(source, index, spec);
    }
    source.push_str("        for (long long inner = 0; inner < 8 && chunk + inner < u.reduction_total; inner++) {\n");
    push_lean_fold(
        source,
        resolved,
        reduce_op,
        quantized,
        chunk_slots,
        element_type,
        "chunk",
        "",
        &[],
    )?;
    source.push_str("        }\n    }\n");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_lean_fold(
    source: &mut String,
    resolved: &BoundOp,
    reduce_op: ScalarOp,
    quantized: &[Option<Codec>],
    chunk_slots: &[(usize, ChunkCodec)],
    element_type: &str,
    chunk_var: &str,
    suffix: &str,
    plain_vectors: &[usize],
) -> Result<(), EmitError> {
    source.push_str(&format!("            long long r = {chunk_var} + inner;\n"));
    let chunk_spec = |index: usize| {
        chunk_slots
            .iter()
            .find(|(slot, _)| *slot == index)
            .map(|(_, spec)| *spec)
    };
    for (index, &codec) in quantized.iter().enumerate() {
        if chunk_spec(index).is_some() || plain_vectors.contains(&index) {
            continue;
        }
        if codec.is_some() {
            source.push_str(&format!(
                "            long long off{index} = row{index} + r;\n"
            ));
        } else {
            source.push_str(&format!(
                "            long long off{index} = lane_base{index} + r * lane_step{index};\n"
            ));
        }
    }
    source.push_str(&format!(
        "            {element_type} scratch[{}];\n",
        resolved.operands().len().max(1)
    ));
    for (index, &codec) in quantized.iter().enumerate() {
        if let Some(spec) = chunk_spec(index) {
            source.push_str(&format!(
                "            scratch[{index}] = {}_chunk{index}{suffix}[inner];\n",
                spec.name
            ));
            continue;
        }
        if plain_vectors.contains(&index) {
            source.push_str(&format!(
                "            scratch[{index}] = plain_chunk{index}{suffix}[inner];\n"
            ));
            continue;
        }
        source.push_str(&format!(
            "            scratch[{index}] = {};\n",
            operand_read(resolved.node, index, &format!("off{index}"), codec)?
        ));
    }
    let value_expr = push_body_steps(
        source,
        resolved.element_body(),
        "            ",
        element_type,
    );
    source.push_str(&format!(
        "            {element_type} value = {value_expr};\n"
    ));
    let combine_expr = scalar_op_expr(reduce_op, &["accumulator", "value"]);
    source.push_str(&format!(
        "            accumulator = seeded ? {combine_expr} : value;\n"
    ));
    source.push_str("            seeded = true;\n");
    Ok(())
}

fn push_lane_major_merge(
    target: Target,
    source: &mut String,
    resolved: &BoundOp,
    reduce_op: ScalarOp,
    element_type: &str,
) -> Result<(), EmitError> {
    source.push_str(&format!(
        "    __shared__ {element_type} lane_partials[{LANE_MAJOR_WARPS}][{}];\n",
        target.wave
    ));
    source.push_str("    lane_partials[fold_warp][lane] = accumulator;\n");
    source.push_str("    __syncthreads();\n");
    source.push_str("    accumulator = lane_partials[0][lane];\n");
    for warp in 1..LANE_MAJOR_WARPS {
        let partial = format!("lane_partials[{warp}][lane]");
        let combined = shuffle_combine_expr(resolved.node, reduce_op, "accumulator", &partial)?;
        source.push_str(&format!("    accumulator = {combined};\n"));
    }
    source.push_str("    if (!in_range) { return; }\n");
    Ok(())
}

fn push_shuffle_merge(
    target: Target,
    source: &mut String,
    resolved: &BoundOp,
    reduce_op: ScalarOp,
    element_type: &str,
    identity: &str,
    block_reduce: bool,
) -> Result<(), EmitError> {
    let mask = target.lane_mask();
    let shuffle_start = target.wave / 2;
    let warp_shift = target.warp_shift();
    let max_warps = target.max_warps_per_block();
    source.push_str("    #pragma unroll\n");
    source.push_str(&format!(
        "    for (int shift = {shuffle_start}; shift > 0; shift >>= 1) {{\n"
    ));
    source.push_str(&format!(
        "        {element_type} shuffled = __shfl_down_sync({mask}, accumulator, shift);\n"
    ));
    let shuffle_expr = shuffle_combine_expr(resolved.node, reduce_op, "accumulator", "shuffled")?;
    source.push_str(&format!("        accumulator = {shuffle_expr};\n"));
    source.push_str("    }\n");

    if block_reduce {
        source.push_str(&format!("    if (blockDim.x > {}u) {{\n", target.wave));
        source.push_str(&format!(
            "        __shared__ {element_type} warp_partials[{max_warps}];\n"
        ));
        source.push_str(&format!(
            "        if (lane == 0u) {{ warp_partials[tid >> {warp_shift}u] = accumulator; }}\n"
        ));
        source.push_str("        __syncthreads();\n");
        source.push_str(&format!(
            "        accumulator = lane < (blockDim.x >> {warp_shift}u) ? warp_partials[lane] : {identity};\n"
        ));
        source.push_str("        #pragma unroll\n");
        source.push_str(&format!(
            "        for (int shift = {shuffle_start}; shift > 0; shift >>= 1) {{\n"
        ));
        source.push_str(&format!(
            "            {element_type} shuffled = __shfl_down_sync({mask}, accumulator, shift);\n"
        ));
        let second_expr =
            shuffle_combine_expr(resolved.node, reduce_op, "accumulator", "shuffled")?;
        source.push_str(&format!("            accumulator = {second_expr};\n"));
        source.push_str("        }\n    }\n");
    }
    Ok(())
}

/// The warp-shuffle cooperative fold — the CUDA counterpart of
/// `crate::msl::push_cooperative_reduce_body`'s non-tiled, non-row-blocked
/// arm (this module has no port of either fast path; see the module doc).
/// One warp per output element: each of the [`WARP_SIZE`] lanes strides
/// through the reduction space (`r = lane, lane + WARP_SIZE, ...`), folds its
/// own private run, then a five-step `__shfl_down_sync` butterfly combines
/// all 32 lanes' partials — `log2(32) == 5` steps, the standard warp-reduce
/// idiom.
#[allow(clippy::too_many_arguments)]
fn push_cooperative_reduce_body(
    target: Target,
    source: &mut String,
    resolved: &BoundOp,
    reduce_op: ScalarOp,
    init: ReduceInit,
    output_axes: &[u16],
    reduce_dims: &[u16],
    rank: usize,
    quantized: &[Option<Codec>],
    element_type: &str,
    epilogue_body: &ComposedBody,
    epilogue_operands: &[(NodeId, Layout, Option<Lookup>)],
    is_broadcast_epilogue: bool,
) -> Result<(), EmitError> {
    let rank_len = rank.max(1);
    let output_rank = output_axes.len();
    let output_rank_len = output_rank.max(1);
    let reduce_rank = reduce_dims.len();
    let reduce_rank_len = reduce_rank.max(1);
    let operand_count = resolved.operands().len();
    // Packed cooperative reductions are already gated by the caller's
    // reassociation permission.  Give each lane a contiguous small chunk so
    // neighboring lanes read neighboring quantized bytes; the prior
    // lane-strided walk made a warp touch 32 separated elements before
    // returning to the same quantization block.
    let packed_chunked = quantized.iter().any(Option::is_some);

    let block_reduce = is_broadcast_epilogue && !packed_chunked;
    let lane_major = lane_major_reduce(resolved, quantized);
    let wave = target.wave;
    let lane_bits = target.lane_bits();
    let warp_shift = target.warp_shift();
    let (leader, lane_start, lane_stride) = if lane_major {
        (
            "fold_warp == 0u",
            "(long long)fold_warp",
            format!("{LANE_MAJOR_WARPS}"),
        )
    } else if block_reduce {
        (
            "tid == 0u",
            "(long long)tid",
            "(long long)blockDim.x".to_string(),
        )
    } else {
        ("lane == 0u", "(long long)lane", wave.to_string())
    };
    if lane_major {
        source.push_str("    unsigned int tid = threadIdx.x;\n");
        source.push_str(&format!("    unsigned int lane = tid & {lane_bits}u;\n"));
        source.push_str(&format!(
            "    unsigned int fold_warp = tid >> {warp_shift}u;\n"
        ));
        source.push_str(&format!(
            "    long long output_index = (long long)blockIdx.x * {wave}LL + (long long)lane;\n"
        ));
        source.push_str("    bool in_range = output_index < u.output_total;\n");
        source.push_str("    if (!in_range) { output_index = 0; }\n");
    } else if block_reduce {
        source.push_str("    long long output_index = (long long)blockIdx.x;\n");
        source.push_str("    if (output_index >= u.output_total) { return; }\n");
        source.push_str("    unsigned int tid = threadIdx.x;\n");
        source.push_str(&format!("    unsigned int lane = tid & {lane_bits}u;\n"));
    } else {
        source.push_str(&format!("    long long output_index = gid / {wave};\n"));
        source.push_str("    if (output_index >= u.output_total) { return; }\n");
        source.push_str(&format!(
            "    unsigned int lane = (unsigned int)(gid % {wave});\n"
        ));
    }

    source.push_str(&format!("    long long full_coord[{rank_len}];\n"));
    for dim in 0..rank {
        source.push_str(&format!("    full_coord[{dim}] = 0;\n"));
    }

    if output_rank > 0 {
        source.push_str(&format!("    long long output_coord[{output_rank_len}];\n"));
        source.push_str("    long long remaining = output_index;\n");
        for index in (0..output_rank).rev() {
            let slot = if is_broadcast_epilogue {
                usize::from(output_axes[index])
            } else {
                index
            };
            source.push_str(&format!(
                "    output_coord[{index}] = remaining % u.output_extents[{slot}]; \
                 remaining /= u.output_extents[{slot}];\n"
            ));
        }
        for (index, dim) in output_axes.iter().enumerate() {
            source.push_str(&format!("    full_coord[{dim}] = output_coord[{index}];\n"));
        }
    }

    for (index, slot) in gather_slots(resolved).into_iter().enumerate() {
        if let Some(gather_slot) = slot {
            push_hoisted_gather_fetch(source, index, gather_slot, rank);
        }
    }

    let (init_expr, seeded_init) = fold_init_tokens(init);
    let identity = cooperative_identity_token(resolved.node, reduce_op)?;
    source.push_str(&format!("    {element_type} accumulator;\n"));
    source.push_str("    bool seeded;\n");
    source.push_str(&format!("    if ({leader}) {{\n"));
    source.push_str(&format!("        accumulator = {init_expr};\n"));
    source.push_str(&format!("        seeded = {seeded_init};\n"));
    source.push_str("    } else {\n");
    source.push_str(&format!("        accumulator = {identity};\n"));
    source.push_str("        seeded = true;\n");
    source.push_str("    }\n");

    let flat_rows = flat_packed_rows(resolved, quantized);
    let chunk_slots = if packed_chunked && flat_rows {
        chunk_slots(quantized)
    } else {
        Vec::new()
    };
    let chunk_spec = |index: usize| {
        chunk_slots
            .iter()
            .find(|(slot, _)| *slot == index)
            .map(|(_, spec)| *spec)
    };
    let lean = packed_chunked
        && reduce_rank >= 1
        && flat_rows
        && lean_gather_admissible(resolved, quantized);
    let guarded = lean && reduce_rank > 1;

    if lean {
        if guarded {
            source.push_str(&contiguity_guard(quantized, reduce_dims));
        }
        push_lean_chunk_loops(
            target,
            source,
            resolved,
            reduce_op,
            output_axes,
            rank,
            reduce_dims[reduce_rank - 1],
            quantized,
            &chunk_slots,
            element_type,
        )?;
        if guarded {
            source.push_str("    }\n    if (!contiguous) {\n");
        }
    }
    let unit_fold = (block_reduce || !packed_chunked)
        && reduce_rank == 1
        && gather_count(resolved) == 0
        && index32_reach_fits(resolved.extents[reduce_dims[0] as usize]);
    if !lean || guarded {
        if unit_fold {
            let (fold_start, fold_step) = if lane_major {
                ("fold_warp", format!("{LANE_MAJOR_WARPS}u"))
            } else if block_reduce {
                ("tid", "blockDim.x".to_string())
            } else {
                ("lane", format!("{wave}u"))
            };
            push_unit_stride_fold_header(source, resolved, output_axes, fold_start, &fold_step);
        } else if packed_chunked {
            source.push_str(&format!(
                "    for (long long chunk = (long long)lane * 8; chunk < u.reduction_total; chunk += {wave} * 8) {{\n"
            ));
            if reduce_rank > 0 {
                push_reduction_coord_decompose(
                    source,
                    "chunk",
                    reduce_rank,
                    reduce_rank_len,
                    "        ",
                );
            }
            if !chunk_slots.is_empty() {
                source.push_str("        long long r = chunk;\n");
            }
            for &(index, spec) in &chunk_slots {
                let (_, layout, _) = &resolved.operands()[index];
                push_packed_matmul_offset(source, index, layout, output_axes, resolved, "        ");
                push_gather_base_add(source, resolved, index, "        ");
                push_chunk_decode(source, index, spec);
            }
            source.push_str("        for (long long inner = 0; inner < 8 && chunk + inner < u.reduction_total; inner++) {\n");
            source.push_str("            long long r = chunk + inner;\n");
        } else {
            source.push_str(&format!(
                "    #pragma unroll 8\n    for (long long r = {lane_start}; r < u.reduction_total; r += {lane_stride}) {{\n"
            ));
        }
        if reduce_rank > 0 && !packed_chunked && !unit_fold {
            push_reduction_coord_decompose(source, "r", reduce_rank, reduce_rank_len, "        ");
        }
        if reduce_rank > 0 && !unit_fold {
            for (index, dim) in reduce_dims.iter().enumerate() {
                source.push_str(&format!(
                    "        full_coord[{dim}] = reduction_coord[{index}];\n"
                ));
            }
        }

        for (index, &codec) in quantized.iter().enumerate() {
            if chunk_spec(index).is_some() {
                continue;
            }
            if codec.is_some() {
                let (_, layout, _) = &resolved.operands()[index];
                push_packed_matmul_offset(source, index, layout, output_axes, resolved, "        ");
            } else if unit_fold {
                let reduce_dim = reduce_dims[0];
                source.push_str(&format!(
                    "        long long off{index} = off_base{index} + (long long)r * u.operand_strides[{index}][{reduce_dim}];\n"
                ));
            } else {
                source.push_str(&format!(
                    "        long long off{index} = u.operand_base[{index}];\n"
                ));
                for dim in 0..rank {
                    source.push_str(&format!(
                        "        off{index} += full_coord[{dim}] * u.operand_strides[{index}][{dim}];\n"
                    ));
                }
            }
            push_gather_base_add(source, resolved, index, "        ");
        }
        source.push_str(&format!(
            "        {element_type} scratch[{}];\n",
            operand_count.max(1)
        ));
        for (index, &codec) in quantized.iter().enumerate() {
            if let Some(spec) = chunk_spec(index) {
                source.push_str(&format!(
                    "        scratch[{index}] = {}_chunk{index}[inner];\n",
                    spec.name
                ));
                continue;
            }
            source.push_str(&format!(
                "        scratch[{index}] = {};\n",
                operand_read(resolved.node, index, &format!("off{index}"), codec)?
            ));
        }
        let value_expr = push_body_steps(source, resolved.element_body(), "        ", element_type);
        source.push_str(&format!("        {element_type} value = {value_expr};\n"));
        let combine_expr = scalar_op_expr(reduce_op, &["accumulator", "value"]);
        source.push_str(&format!(
            "        accumulator = seeded ? {combine_expr} : value;\n"
        ));
        source.push_str("        seeded = true;\n");
        if packed_chunked && reduce_rank > 0 {
            push_reduction_coord_carry(source, reduce_rank);
        }
        source.push_str("    }\n");
        if packed_chunked {
            source.push_str("    }\n");
        }
        if guarded {
            source.push_str("    }\n");
        }
    }

    if lane_major {
        push_lane_major_merge(target, source, resolved, reduce_op, element_type)?;
    } else {
        push_shuffle_merge(
            target,
            source,
            resolved,
            reduce_op,
            element_type,
            identity,
            block_reduce,
        )?;
    }

    if is_broadcast_epilogue {
        if !lane_major {
            // Every lane participates in the broadcast write below. The
            // down-shuffle tree leaves the complete reduction only in lane 0;
            // without this broadcast, the other lanes reuse their partial sums
            // as if they were the norm, corrupting every other output
            // coordinate.
            let broadcast = target.shfl_broadcast_into("accumulator", "accumulator", "0");
            source.push_str(&format!("    {broadcast}\n"));
        }
        // Recreate the non-reduction coordinate after the fold, whose loop
        // leaves `full_coord` holding its last reduction coordinate. Each
        // lane then owns a strided share of the full output row.
        for dim in 0..rank {
            source.push_str(&format!("    full_coord[{dim}] = 0;\n"));
        }
        for (index, dim) in output_axes.iter().enumerate() {
            source.push_str(&format!("    full_coord[{dim}] = output_coord[{index}];\n"));
        }
        let unit_epilogue = block_reduce
            && reduce_rank == 1
            && gather_count(resolved) == 0
            && !reduce_epilogue_is_identity(epilogue_body, epilogue_operands)
            && index32_reach_fits(resolved.extents[reduce_dims[0] as usize]);
        let hoisted = (reduce_rank > 0
            && !reduce_epilogue_is_identity(epilogue_body, epilogue_operands))
        .then(|| {
            hoisted_broadcast_epilogue(
                epilogue_body,
                epilogue_operands,
                reduce_dims,
                unit_epilogue,
                rank,
                element_type,
                "        ",
            )
        });
        if let Some(hoisted) = &hoisted {
            source.push_str(&hoisted.before_loop);
        }
        if let (true, Some(hoisted)) = (unit_epilogue, &hoisted) {
            let (start, step) = if lane_major {
                ("fold_warp", format!("{LANE_MAJOR_WARPS}u"))
            } else {
                ("tid", "blockDim.x".to_string())
            };
            push_unit_stride_broadcast_loop(
                source,
                hoisted,
                output_axes,
                reduce_dims[0],
                start,
                &step,
            );
            return Ok(());
        }
        source.push_str(&format!(
            "    #pragma unroll 8\n    for (long long r = {lane_start}; r < u.reduction_total; r += {lane_stride}) {{\n"
        ));
        if reduce_rank > 0 {
            source.push_str(&format!(
                "        long long broadcast_reduce_coord[{reduce_rank_len}];\n"
            ));
            if reduce_rank == 1 {
                source.push_str("        broadcast_reduce_coord[0] = r;\n");
            } else {
                source.push_str("        long long broadcast_remaining = r;\n");
                for index in (0..reduce_rank).rev() {
                    source.push_str(&format!(
                        "        broadcast_reduce_coord[{index}] = broadcast_remaining % u.reduction_extents[{index}]; broadcast_remaining /= u.reduction_extents[{index}];\n"
                    ));
                }
            }
            source.push_str(&format!(
                "        long long broadcast_full_coord[{rank_len}];\n"
            ));
            for dim in 0..rank {
                source.push_str(&format!(
                    "        broadcast_full_coord[{dim}] = full_coord[{dim}];\n"
                ));
            }
            for (index, dim) in reduce_dims.iter().enumerate() {
                source.push_str(&format!(
                    "        broadcast_full_coord[{dim}] = broadcast_reduce_coord[{index}];\n"
                ));
            }
            source.push_str("        long long broadcast_out_offset = u.out_base;\n");
            for dim in 0..rank {
                source.push_str(&format!(
                    "        broadcast_out_offset += broadcast_full_coord[{dim}] * u.broadcast_out_strides[{dim}];\n"
                ));
            }
            match &hoisted {
                Some(hoisted) => {
                    source.push_str(&hoisted.in_loop);
                    source.push_str(&format!(
                        "        out[broadcast_out_offset] = {};\n",
                        hoisted.value
                    ));
                }
                None => push_reduce_epilogue_write(
                    source,
                    epilogue_body,
                    epilogue_operands,
                    rank,
                    element_type,
                    "        ",
                    |dim| format!("broadcast_full_coord[{dim}]"),
                    "accumulator",
                    "broadcast_out_offset",
                ),
            }
        }
        source.push_str("    }\n");
        return Ok(());
    }
    source.push_str("    if (lane != 0u) { return; }\n");
    source.push_str("    long long out_offset = u.out_base;\n");
    for dim in 0..rank {
        source.push_str(&format!(
            "    out_offset += full_coord[{dim}] * u.out_strides[{dim}];\n"
        ));
    }
    push_reduce_epilogue_write(
        source,
        epilogue_body,
        epilogue_operands,
        output_rank,
        element_type,
        "    ",
        |dim| {
            if output_rank > 0 {
                format!("output_coord[{dim}]")
            } else {
                "0".to_string()
            }
        },
        "accumulator",
        "out_offset",
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)] // operand storage types travel with the emitted signature
fn render_reduce(
    target: Target,
    resolved: &BoundOp,
    entry: &str,
    quantized: &[Option<Codec>],
    numeric_policy: NumericPolicy,
    device: EmitDevice,
    grouped: Option<&GroupedGemm>,
    operand_types: &[&str],
) -> Result<(String, &'static str), EmitError> {
    let word_c = word_c(&target)?;
    let BoundOpKind::Reduce {
        reduce_op,
        init,
        output_axes,
        epilogue_body,
        epilogue_operands,
        epilogue_broadcast_axes,
        ..
    } = &resolved.kind
    else {
        return Err(EmitError::RenderKindMismatch {
            node: resolved.node,
            expected: "keep::reduce fold",
            found: resolved.kind.name(),
        });
    };
    let rank = resolved.extents.len();
    let rank_len = rank.max(1);
    let operand_count = resolved.operands().len();
    let is_broadcast_epilogue = !epilogue_broadcast_axes.is_empty();
    let output_rank = if is_broadcast_epilogue {
        rank
    } else {
        output_axes.len()
    };
    let output_rank_len = output_rank.max(1);
    let reduce_dims = reduction_dims(resolved, output_axes);
    let reduce_rank = reduce_dims.len();
    let reduce_rank_len = reduce_rank.max(1);
    let gather_count = gather_count(resolved);
    let gather_slots = gather_slots(resolved);
    let element_type = type_token(target, resolved.node, resolved.dtype)?;
    let epilogue_operand_count = epilogue_operands.len();

    let uniform_inputs = operand_types.iter().zip(quantized)
        .all(|(&token, codec)| codec.is_some() || token == element_type);
    let staged = (target.card_asm && uniform_inputs)
        .then(|| staged_matvec_plan(target, resolved, quantized, numeric_policy, device))
        .flatten()
        .filter(|_| grouped.is_none());
    let planned = (target.card_asm && uniform_inputs)
        .then(|| mma_gemm_plan(resolved, quantized, numeric_policy))
        .flatten()
        .filter(|_| staged.is_none() && grouped.is_none());
    let gemm = grouped.map(|plan| &plan.gemm).or(planned.as_ref());
    let route = grouped.map(|plan| &plan.route);
    let mut source = String::new();
    preamble(target, &mut source, element_type);
    push_packed_levels(target, &mut source, quantized, resolved.node)?;
    if gemm.is_some() {
        source.push_str(MMA_INSTRUCTION);
        source.push_str(MMA_GEMM_HELPERS);
        if gemm.is_some_and(|plan| plan.codec == Codec::Float16) {
            source.push_str(MMA_F16_HELPER);
        }
    }
    if let Some(int8) = gemm.and_then(|plan| plan.int8.as_ref()) {
        source.push_str(INT8_MMA_INSTRUCTION);
        source.push_str(&int8.dot.helpers);
    }
    if let Some(plan) = &staged {
        source.push_str(&plan.dot.helpers);
    }

    source.push_str("struct Uniforms {\n");
    source.push_str(&format!("    {word_c} output_total;\n"));
    source.push_str(&format!("    {word_c} reduction_total;\n"));
    source.push_str(&format!(
        "    {word_c} output_extents[{output_rank_len}];\n"
    ));
    source.push_str(&format!(
        "    {word_c} reduction_extents[{reduce_rank_len}];\n"
    ));
    source.push_str(&format!("    {word_c} operand_base[{operand_count}];\n"));
    source.push_str(&format!(
        "    {word_c} operand_strides[{operand_count}][{rank_len}];\n"
    ));
    source.push_str(&format!("    {word_c} out_base;\n"));
    source.push_str(&format!("    {word_c} out_strides[{rank_len}];\n"));
    if epilogue_operand_count > 0 {
        source.push_str(&format!(
            "    {word_c} epilogue_operand_base[{epilogue_operand_count}];\n"
        ));
        source.push_str(&format!(
            "    {word_c} epilogue_operand_strides[{epilogue_operand_count}][{output_rank_len}];\n"
        ));
    }
    if is_broadcast_epilogue {
        source.push_str(&format!(
            "    {word_c} broadcast_out_strides[{rank_len}];\n"
        ));
    }
    push_gather_uniform_fields(&mut source, word_c, gather_count, rank_len);
    source.push_str("};\n\n");

    kernel_signature_with_operand_types(
        target,
        &mut source,
        quantized,
        epilogue_operand_count,
        gather_count,
        entry,
        element_type,
        operand_types,
    );
    if route.is_some() {
        source = source.replacen(
            "unsigned int* __restrict__ fault\n",
            "unsigned int* __restrict__ fault,\n    const unsigned int* __restrict__ route_compaction\n",
            1,
        );
    }

    let reduce_path = if let Some(plan) = &staged {
        source = source.replacen(
            "__global__ void ",
            &format!("__global__ void __launch_bounds__({STAGED_THREADS}) "),
            1,
        );
        if plan.scratch {
            let (last_parameter, with_scratch) = if gather_count > 0 {
                (
                    "unsigned int* __restrict__ fault\n",
                    "unsigned int* __restrict__ fault,\n    const int* __restrict__ staged_scratch\n",
                )
            } else {
                (
                    "const Uniforms* __restrict__ u_ptr\n",
                    "const Uniforms* __restrict__ u_ptr,\n    const int* __restrict__ staged_scratch\n",
                )
            };
            source = source.replacen(last_parameter, with_scratch, 1);
        }
        push_staged_matvec_body(&mut source, resolved, plan)?;
        "staged-matvec"
    } else if let Some(plan) = gemm {
        source = source.replacen(
            "__global__ void ",
            &format!("__global__ void __launch_bounds__({GEMM_THREADS}, 2) "),
            1,
        );
        push_mma_gemm_body(&mut source, resolved, plan, element_type, route)?;
        if route.is_some() {
            "mma-gemm-grouped"
        } else if plan.int8.is_some() {
            "mma-gemm-int8"
        } else {
            "mma-gemm"
        }
    } else if let Some(tile_index) = (target.card_asm && uniform_inputs)
        .then(|| row_tile_axis(resolved, quantized, numeric_policy))
        .flatten()
    {
        push_row_tiled_cooperative_body(
            &mut source,
            resolved,
            quantized,
            element_type,
            tile_index,
        )?;
        "row-tile-cooperative"
    } else if reduce_is_cooperative(resolved, quantized, numeric_policy) {
        push_cooperative_reduce_body(
            target,
            &mut source,
            resolved,
            *reduce_op,
            *init,
            output_axes,
            &reduce_dims,
            rank,
            quantized,
            element_type,
            epilogue_body,
            epilogue_operands,
            is_broadcast_epilogue,
        )?;
        "cooperative-reduce"
    } else {
        push_serial_reduce_body(
            &mut source,
            resolved,
            *reduce_op,
            *init,
            output_axes,
            &reduce_dims,
            rank,
            rank_len,
            output_rank,
            output_rank_len,
            reduce_rank,
            reduce_rank_len,
            operand_count,
            &gather_slots,
            quantized,
            element_type,
            epilogue_body,
            epilogue_operands,
            is_broadcast_epilogue,
        )?;
        "serial-reduce"
    };
    source.push_str("}\n");
    Ok((source, reduce_path))
}

fn render_scan(
    target: Target,
    resolved: &BoundOp,
    entry: &str,
    quantized: &[Option<Codec>],
) -> Result<String, EmitError> {
    let word_c = word_c(&target)?;
    let BoundOpKind::Reduce {
        reduce_op, init, ..
    } = &resolved.kind
    else {
        return Err(EmitError::RenderKindMismatch {
            node: resolved.node,
            expected: "keep::scan fold",
            found: resolved.kind.name(),
        });
    };
    let rank = resolved.extents.len();
    let rank_len = rank.max(1);
    let outer_rank = rank.saturating_sub(1);
    let outer_rank_len = outer_rank.max(1);
    let last_dim = rank.saturating_sub(1);
    let operand_count = resolved.operands().len();
    let gather_count = gather_count(resolved);
    let gather_slots = gather_slots(resolved);
    let element_type = type_token(target, resolved.node, resolved.dtype)?;

    let mut source = String::new();
    preamble(target, &mut source, element_type);
    push_packed_levels(target, &mut source, quantized, resolved.node)?;

    source.push_str("struct Uniforms {\n");
    source.push_str(&format!("    {word_c} outer_total;\n"));
    source.push_str(&format!("    {word_c} inner_len;\n"));
    source.push_str(&format!("    {word_c} outer_extents[{outer_rank_len}];\n"));
    source.push_str(&format!("    {word_c} operand_base[{operand_count}];\n"));
    source.push_str(&format!(
        "    {word_c} operand_strides[{operand_count}][{rank_len}];\n"
    ));
    source.push_str(&format!("    {word_c} out_base;\n"));
    source.push_str(&format!("    {word_c} out_strides[{rank_len}];\n"));
    push_gather_uniform_fields(&mut source, word_c, gather_count, rank_len);
    source.push_str("};\n\n");

    kernel_signature(
        target,
        &mut source,
        quantized,
        0,
        gather_count,
        entry,
        element_type,
    );
    source.push_str("    if (gid != 0) { return; }\n");

    if outer_rank > 0 {
        source.push_str(&format!("    long long outer_coord[{outer_rank_len}];\n"));
    }

    let (init_expr, seeded_init) = fold_init_tokens(*init);
    source.push_str(&format!("    {element_type} accumulator = {init_expr};\n"));
    source.push_str(&format!("    bool seeded = {seeded_init};\n"));

    source.push_str("    for (long long outer = 0; outer < u.outer_total; outer++) {\n");
    if outer_rank > 0 {
        source.push_str("        long long remaining = outer;\n");
        for dim in (0..outer_rank).rev() {
            source.push_str(&format!(
                "        outer_coord[{dim}] = remaining % u.outer_extents[{dim}]; \
                 remaining /= u.outer_extents[{dim}];\n"
            ));
        }
    }
    for (index, gather_slot) in gather_slots.iter().enumerate() {
        source.push_str(&format!(
            "        long long running{index} = u.operand_base[{index}];\n"
        ));
        for dim in 0..outer_rank {
            source.push_str(&format!(
                "        running{index} += outer_coord[{dim}] * u.operand_strides[{index}][{dim}];\n"
            ));
        }
        if let Some(slot) = gather_slot {
            source.push_str(&format!(
                "        long long gather_running{index} = u.gather_index_base[{slot}];\n"
            ));
            for dim in 0..outer_rank {
                source.push_str(&format!(
                    "        gather_running{index} += outer_coord[{dim}] * u.gather_index_strides[{slot}][{dim}];\n"
                ));
            }
        }
    }
    source.push_str("        long long out_running = u.out_base;\n");
    for dim in 0..outer_rank {
        source.push_str(&format!(
            "        out_running += outer_coord[{dim}] * u.out_strides[{dim}];\n"
        ));
    }

    source.push_str("        for (long long step = 0; step < u.inner_len; step++) {\n");
    source.push_str(&format!(
        "            {element_type} scratch[{}];\n",
        operand_count.max(1)
    ));
    for (index, gather_slot) in gather_slots.iter().enumerate() {
        if let Some(slot) = gather_slot {
            source.push_str(&format!(
                "            long long fetched{index} = (long long)gather_idx{slot}[gather_running{index}];\n"
            ));
            push_gather_fault_check(&mut source, index, *slot, "            ");
            source.push_str(&format!(
                "            fetched{index} = max((long long)0, min(fetched{index}, u.gather_extent[{slot}] - 1));\n"
            ));
            source.push_str(&format!(
                "            long long read_off{index} = running{index} + fetched{index} * u.gather_element_stride[{slot}];\n"
            ));
            source.push_str(&format!(
                "            scratch[{index}] = {};\n",
                operand_read(
                    resolved.node,
                    index,
                    &format!("read_off{index}"),
                    quantized[index]
                )?
            ));
            source.push_str(&format!(
                "            gather_running{index} += u.gather_index_strides[{slot}][{last_dim}];\n"
            ));
        } else {
            source.push_str(&format!(
                "            scratch[{index}] = {};\n",
                operand_read(
                    resolved.node,
                    index,
                    &format!("running{index}"),
                    quantized[index]
                )?
            ));
        }
        source.push_str(&format!(
            "            running{index} += u.operand_strides[{index}][{last_dim}];\n"
        ));
    }
    let value_expr = push_body_steps(
        &mut source,
        resolved.element_body(),
        "            ",
        element_type,
    );
    source.push_str(&format!(
        "            {element_type} value = {value_expr};\n"
    ));
    let combine_expr = scalar_op_expr(*reduce_op, &["accumulator", "value"]);
    source.push_str(&format!(
        "            accumulator = seeded ? {combine_expr} : value;\n"
    ));
    source.push_str("            seeded = true;\n");
    source.push_str("            out[out_running] = accumulator;\n");
    source.push_str(&format!(
        "            out_running += u.out_strides[{last_dim}];\n"
    ));
    source.push_str("        }\n");
    source.push_str("    }\n");
    source.push_str("}\n");
    Ok(source)
}

/// CUDA C source for unpacking one element of a `Q4_K` super-block — ports
/// `crate::msl::Q4K_UNPACK_MSL`'s `q4k_element` exactly (see that constant's
/// own doc for the bit layout, `get_scale_min_k4`'s two easy-to-get-wrong
/// details, and the nibble-order gotcha). This module skips the header-
/// amortized `q4k_header_for`/`q4k_value`/`q4k_run8` trio: those exist only
/// to feed `crate::msl`'s row-blocked fast path, which has no CUDA port yet
/// (see the module doc) — every read here goes through the fully generic
/// per-element accessor.
pub const Q4K_UNPACK_CUDA: &str = "\
__device__ __forceinline__ unsigned char q4k_scale(const unsigned char *scales, unsigned int sub_block) {
    if (sub_block < 4u) { return scales[sub_block] & 63; }
    return (scales[sub_block + 4u] & 0x0F) | ((scales[sub_block - 4u] >> 6) << 4);
}

__device__ __forceinline__ unsigned char q4k_min(const unsigned char *scales, unsigned int sub_block) {
    if (sub_block < 4u) { return scales[sub_block + 4u] & 63; }
    return (scales[sub_block + 4u] >> 4) | ((scales[sub_block] >> 6) << 4);
}

__device__ __forceinline__ float q4k_element(const unsigned char *block, unsigned int index) {
    unsigned short d_bits = (unsigned short)((unsigned int)block[0] | ((unsigned int)block[1] << 8));
    unsigned short dmin_bits = (unsigned short)((unsigned int)block[2] | ((unsigned int)block[3] << 8));
    float d = __half2float(__ushort_as_half(d_bits));
    float dmin = __half2float(__ushort_as_half(dmin_bits));

    const unsigned char *scales = block + 4;
    const unsigned char *qs = block + 16;

    unsigned int group = index / 64u;
    unsigned int within = index % 64u;
    int low_nibble = within < 32u;
    unsigned int sub_block = 2u * group + (low_nibble ? 0u : 1u);
    unsigned int byte_index = group * 32u + (within % 32u);

    float scale = d * (float)q4k_scale(scales, sub_block);
    float minimum = dmin * (float)q4k_min(scales, sub_block);
    unsigned char nibble = low_nibble ? (qs[byte_index] & 0x0Fu) : (qs[byte_index] >> 4u);
    return scale * (float)nibble - minimum;
}

__device__ __forceinline__ void q4k_chunk8(const unsigned char *block, unsigned int index, float *out) {
    unsigned short d_bits = (unsigned short)((unsigned int)block[0] | ((unsigned int)block[1] << 8));
    unsigned short dmin_bits = (unsigned short)((unsigned int)block[2] | ((unsigned int)block[3] << 8));
    float d = __half2float(__ushort_as_half(d_bits));
    float dmin = __half2float(__ushort_as_half(dmin_bits));

    const unsigned char *scales = block + 4;
    unsigned int group = index / 64u;
    unsigned int within = index % 64u;
    int low_nibble = within < 32u;
    unsigned int sub_block = 2u * group + (low_nibble ? 0u : 1u);
    unsigned int byte_index = group * 32u + (within % 32u);

    float scale = d * (float)q4k_scale(scales, sub_block);
    float minimum = dmin * (float)q4k_min(scales, sub_block);
    uint2 packed = *(const uint2 *)(block + 16u + byte_index);
    #pragma unroll
    for (int slot = 0; slot < 8; slot++) {
        unsigned int word = slot < 4 ? packed.x : packed.y;
        unsigned int byte = (word >> (8u * (slot & 3))) & 0xFFu;
        unsigned int nibble = low_nibble ? (byte & 0x0Fu) : (byte >> 4u);
        out[slot] = scale * (float)nibble - minimum;
    }
}
";

pub const Q4K_BLOCK_BYTES: usize = proxima_gguf::quant::q4_k::BLOCK_BYTES;
pub const Q4K_BLOCK_ELEMENTS: usize = proxima_gguf::quant::q4_k::QK_K;

/// CUDA C source for unpacking one element of a `Q6_K` super-block — ports
/// `crate::msl::Q6K_UNPACK_MSL`'s `q6k_element`/`q6k_value` (see that
/// constant's own doc for the two-half/four-lane/`qh`-shared bit layout and
/// why `d` trails the block rather than leading it).
pub const Q6K_UNPACK_CUDA: &str = "\
__device__ __forceinline__ float q6k_element(const unsigned char *block, unsigned int index) {
    unsigned short d_bits = (unsigned short)((unsigned int)block[208] | ((unsigned int)block[209] << 8));
    float d = __half2float(__ushort_as_half(d_bits));

    unsigned int half_index = index / 128u;
    unsigned int local = index % 128u;
    unsigned int l = local % 32u;
    unsigned int lane = local / 32u;
    unsigned int sub_block_in_half = l / 16u;

    const unsigned char *ql = block + half_index * 64u;
    const unsigned char *qh = block + 128u + half_index * 32u;
    const unsigned char *scales = block + 192u;

    unsigned char ql_byte = (lane % 2u == 0u) ? ql[l] : ql[l + 32u];
    unsigned char nibble = (lane < 2u) ? (ql_byte & 0x0Fu) : (ql_byte >> 4u);
    unsigned char high2 = (qh[l] >> (unsigned char)(lane * 2u)) & 0x03u;
    unsigned char level = nibble | (high2 << 4u);

    unsigned char scale_byte = scales[half_index * 8u + sub_block_in_half + lane * 2u];
    float scale = (float)(signed char)scale_byte;
    float quant = (float)level - 32.0f;
    return d * scale * quant;
}
__device__ __forceinline__ void q6k_chunk8(const unsigned char *block, unsigned int index, float *out) {
    unsigned short d_bits = (unsigned short)((unsigned int)block[208] | ((unsigned int)block[209] << 8));
    float d = __half2float(__ushort_as_half(d_bits));

    unsigned int half_index = index / 128u;
    unsigned int local = index % 128u;
    unsigned int l = local % 32u;
    unsigned int lane = local / 32u;
    unsigned int sub_block_in_half = l / 16u;

    const unsigned short *ql_pairs = (const unsigned short *)(block + half_index * 64u + (lane % 2u) * 32u + l);
    const unsigned short *qh_pairs = (const unsigned short *)(block + 128u + half_index * 32u + l);
    float scale = (float)(signed char)block[192u + half_index * 8u + sub_block_in_half + lane * 2u];
    #pragma unroll
    for (int pair = 0; pair < 4; pair++) {
        unsigned int ql_word = (unsigned int)ql_pairs[pair];
        unsigned int qh_word = (unsigned int)qh_pairs[pair];
        #pragma unroll
        for (int byte = 0; byte < 2; byte++) {
            unsigned int ql_byte = (ql_word >> (8u * byte)) & 0xFFu;
            unsigned int qh_byte = (qh_word >> (8u * byte)) & 0xFFu;
            unsigned int nibble = (lane < 2u) ? (ql_byte & 0x0Fu) : (ql_byte >> 4u);
            unsigned int high2 = (qh_byte >> (lane * 2u)) & 0x03u;
            unsigned int level = nibble | (high2 << 4u);
            out[2 * pair + byte] = d * scale * ((float)level - 32.0f);
        }
    }
}
";

pub const Q6K_BLOCK_BYTES: usize = proxima_gguf::quant::q6_k::BLOCK_BYTES;

/// CUDA C source for unpacking one element of a `Q5_K` super-block — ports
/// `crate::msl::Q5K_UNPACK_MSL`'s `q5k_element`/`q5k_value` (see that
/// constant's own doc for the `qh` high-bit-plane layout distinct from both
/// `Q4_K` and `Q6_K`).
pub const Q5K_UNPACK_CUDA: &str = "\
__device__ __forceinline__ float q5k_element(const unsigned char *block, unsigned int index) {
    unsigned short d_bits = (unsigned short)((unsigned int)block[0] | ((unsigned int)block[1] << 8));
    unsigned short dmin_bits = (unsigned short)((unsigned int)block[2] | ((unsigned int)block[3] << 8));
    float d = __half2float(__ushort_as_half(d_bits));
    float dmin = __half2float(__ushort_as_half(dmin_bits));
    const unsigned char *scales = block + 4;
    const unsigned char *qh = block + 16;
    const unsigned char *qs = block + 48;

    unsigned int chunk = index / 64u;
    unsigned int within = index % 64u;
    int low = within < 32u;
    unsigned int sub_block = 2u * chunk + (low ? 0u : 1u);
    unsigned int offset = within % 32u;

    unsigned char scale = q4k_scale(scales, sub_block);
    unsigned char minimum = q4k_min(scales, sub_block);
    unsigned char mask = low ? (unsigned char)(1u << (2u * chunk)) : (unsigned char)(2u << (2u * chunk));

    unsigned char qs_byte = qs[chunk * 32u + offset];
    unsigned char nibble = low ? (qs_byte & 0x0Fu) : (qs_byte >> 4u);
    float high = (qh[offset] & mask) != 0u ? 16.0f : 0.0f;
    return d * (float)scale * ((float)nibble + high) - dmin * (float)minimum;
}
";

pub const Q5K_BLOCK_BYTES: usize = proxima_gguf::quant::q5_k::BLOCK_BYTES;

/// CUDA C source for unpacking one element of a `Q8_0` block — ports
/// `crate::msl::q8_0_unpack_msl`'s `q8_0_element` exactly: a flat 32-element
/// block, one `f16` scale, no sub-block structure.
pub const Q8_0_UNPACK_CUDA: &str = "\
__device__ __forceinline__ float q8_0_element(const unsigned char *block, unsigned int index) {
    unsigned short d_bits = (unsigned short)((unsigned int)block[0] | ((unsigned int)block[1] << 8));
    float d = __half2float(__ushort_as_half(d_bits));
    signed char level = (signed char)block[2u + index];
    return (float)level * d;
}
__device__ __forceinline__ void q8_0_chunk8(const unsigned char *block, unsigned int index, float *out) {
    unsigned short d_bits = (unsigned short)((unsigned int)block[0] | ((unsigned int)block[1] << 8));
    float d = __half2float(__ushort_as_half(d_bits));
    const unsigned short *pairs = (const unsigned short *)(block + 2u + index);
    #pragma unroll
    for (int pair = 0; pair < 4; pair++) {
        unsigned int word = (unsigned int)pairs[pair];
        out[2 * pair] = (float)((signed char)(word & 0xFFu)) * d;
        out[2 * pair + 1] = (float)((signed char)(word >> 8u)) * d;
    }
}
";

pub const Q8_0_BLOCK_BYTES: usize = proxima_gguf::quant::q8_0::BLOCK_BYTES;
pub const Q8_0_BLOCK_ELEMENTS: usize = proxima_gguf::quant::q8_0::QK8_0;

/// CUDA C source for unpacking one element of a `Q4_0` block — ports
/// `crate::msl::q4_0_unpack_msl`'s `q4_0_element` exactly: llama.cpp's
/// simplest legacy 4-bit format, `value = (nibble - 8) * d`.
pub const Q4_0_UNPACK_CUDA: &str = "\
__device__ __forceinline__ float q4_0_element(const unsigned char *block, unsigned int index) {
    unsigned short d_bits = (unsigned short)((unsigned int)block[0] | ((unsigned int)block[1] << 8));
    float d = __half2float(__ushort_as_half(d_bits));
    unsigned char byte = block[2u + (index % 16u)];
    int nibble = (index < 16u) ? (int)(byte & 0x0Fu) : (int)(byte >> 4u);
    return (float)(nibble - 8) * d;
}
__device__ __forceinline__ void q4_0_chunk8(const unsigned char *block, unsigned int index, float *out) {
    const unsigned short *halves = (const unsigned short *)block;
    float d = __half2float(__ushort_as_half(halves[0]));
    const unsigned short *pairs = halves + 1u + (index % 16u) / 2u;
    #pragma unroll
    for (int pair = 0; pair < 4; pair++) {
        unsigned int word = (unsigned int)pairs[pair];
        unsigned int low = word & 0xFFu;
        unsigned int high = word >> 8u;
        int low_nibble = (index < 16u) ? (int)(low & 0x0Fu) : (int)(low >> 4u);
        int high_nibble = (index < 16u) ? (int)(high & 0x0Fu) : (int)(high >> 4u);
        out[2 * pair] = (float)(low_nibble - 8) * d;
        out[2 * pair + 1] = (float)(high_nibble - 8) * d;
    }
}
";

pub const Q4_0_BLOCK_BYTES: usize = proxima_gguf::quant::q4_0::BLOCK_BYTES;
pub const Q4_0_BLOCK_ELEMENTS: usize = proxima_gguf::quant::q4_0::QK4_0;

/// CUDA C source for unpacking one element of a `Q5_0` block — ports
/// `crate::msl::q5_0_unpack_msl`'s `q5_0_element` exactly: 22-byte block,
/// `d` f16 at 0, `qh` at 2, `qs` nibbles at 6, `value = (level - 16) * d`.
pub const Q5_0_UNPACK_CUDA: &str = "\
__device__ __forceinline__ float q5_0_element(const unsigned char *block, unsigned int index) {
    unsigned short d_bits = (unsigned short)((unsigned int)block[0] | ((unsigned int)block[1] << 8));
    float d = __half2float(__ushort_as_half(d_bits));
    unsigned int qh = (unsigned int)block[2] | ((unsigned int)block[3] << 8) | ((unsigned int)block[4] << 16) | ((unsigned int)block[5] << 24);
    bool high_half = index >= 16u;
    unsigned int local = high_half ? (index - 16u) : index;
    unsigned int byte = (unsigned int)block[6u + local];
    unsigned int level;
    if (high_half) {
        level = (byte >> 4u) | ((qh >> (local + 12u)) & 0x10u);
    } else {
        level = (byte & 0x0Fu) | (((qh >> local) << 4u) & 0x10u);
    }
    return ((float)level - 16.0f) * d;
}
";

pub const Q5_0_BLOCK_BYTES: usize = proxima_gguf::quant::q5_0::BLOCK_BYTES;
pub const Q5_0_BLOCK_ELEMENTS: usize = proxima_gguf::quant::q5_0::QK5_0;

/// CUDA C source for unpacking one element of a `Q1_0` block (PrismML `dequantize_row_q1_0`):
/// 18-byte block, `d` f16 at 0, one sign bit per element from byte 2 (LSB first),
/// `value = bit ? d : -d`.
pub const Q1_0_UNPACK_CUDA: &str = "\
__device__ __forceinline__ float q1_0_element(const unsigned char *block, unsigned int index) {
    unsigned short d_bits = (unsigned short)((unsigned int)block[0] | ((unsigned int)block[1] << 8));
    float d = __half2float(__ushort_as_half(d_bits));
    unsigned int bit = ((unsigned int)block[2u + (index >> 3u)] >> (index & 7u)) & 1u;
    return bit ? d : -d;
}
__device__ __forceinline__ void q1_0_chunk8(const unsigned char *block, unsigned int index, float *out) {
    unsigned short d_bits = (unsigned short)((unsigned int)block[0] | ((unsigned int)block[1] << 8));
    float d = __half2float(__ushort_as_half(d_bits));
    unsigned int bits = (unsigned int)block[2u + (index >> 3u)];
    #pragma unroll
    for (int slot = 0; slot < 8; slot++) {
        out[slot] = ((bits >> slot) & 1u) ? d : -d;
    }
}
";

pub const Q1_0_BLOCK_BYTES: usize = proxima_gguf::quant::q1_0::BLOCK_BYTES;
pub const Q1_0_BLOCK_ELEMENTS: usize = proxima_gguf::quant::q1_0::QK_Q1_0;

/// CUDA C source for unpacking one element of a `Q2_0` or `PQ2_0` block (PrismML
/// `dequantize_row_q2_0` / `dequantize_row_pq2_0`): `d` f16 at 0, two bits per element from
/// byte 2 (LSB first), `value = (code - 1) * d`. The two codecs share this body and differ
/// only in the block stride the caller applies.
pub const Q2_0_UNPACK_CUDA: &str = "\
__device__ __forceinline__ float q2_0_element(const unsigned char *block, unsigned int index) {
    unsigned short d_bits = (unsigned short)((unsigned int)block[0] | ((unsigned int)block[1] << 8));
    float d = __half2float(__ushort_as_half(d_bits));
    unsigned int code = ((unsigned int)block[2u + (index >> 2u)] >> ((index & 3u) * 2u)) & 3u;
    return ((float)code - 1.0f) * d;
}
__device__ __forceinline__ void q2_0_chunk8(const unsigned char *block, unsigned int index, float *out) {
    unsigned short d_bits = (unsigned short)((unsigned int)block[0] | ((unsigned int)block[1] << 8));
    float d = __half2float(__ushort_as_half(d_bits));
    unsigned int bits = (unsigned int)*(const unsigned short *)(block + 2u + (index >> 2u));
    #pragma unroll
    for (int slot = 0; slot < 8; slot++) {
        out[slot] = ((float)((bits >> (2u * slot)) & 3u) - 1.0f) * d;
    }
}
";

pub const Q2_0_BLOCK_BYTES: usize = proxima_gguf::quant::q2_0::BLOCK_BYTES;
pub const Q2_0_BLOCK_ELEMENTS: usize = proxima_gguf::quant::q2_0::QK_Q2_0;
pub const PQ2_0_BLOCK_BYTES: usize = proxima_gguf::quant::pq2_0::BLOCK_BYTES;
pub const PQ2_0_BLOCK_ELEMENTS: usize = proxima_gguf::quant::pq2_0::QK_PQ2_0;

/// CUDA C source for unpacking one element of a `PTQ1_0` block (PrismML
/// `dequantize_row_ptq1_0`): 28-byte block, `qs[24]` then `qh[2]` then `d` f16 at 26. Elements
/// 0..80 are the five trits of `qs[0..16]` (element `n * 16 + m` is trit `n` of byte `m`),
/// 80..120 the five trits of `qs[16..24]` (`n * 8 + m`), 120..128 the four trits of `qh`
/// (`n * 2 + m`). Trit `n` of byte `b` is `((b * 3^n mod 256) * 3 >> 8) - 1`, times `d`.
pub const PTQ1_0_UNPACK_CUDA: &str = "\
__device__ __forceinline__ float ptq1_0_element(const unsigned char *block, unsigned int index) {
    unsigned short d_bits = (unsigned short)((unsigned int)block[26] | ((unsigned int)block[27] << 8));
    float d = __half2float(__ushort_as_half(d_bits));
    unsigned int byte_index;
    unsigned int position;
    if (index < 80u) {
        byte_index = index & 15u;
        position = index >> 4u;
    } else if (index < 120u) {
        byte_index = 16u + ((index - 80u) & 7u);
        position = (index - 80u) >> 3u;
    } else {
        byte_index = 24u + ((index - 120u) & 1u);
        position = (index - 120u) >> 1u;
    }
    unsigned int power = position == 0u ? 1u : position == 1u ? 3u : position == 2u ? 9u : position == 3u ? 27u : 81u;
    unsigned int scaled = ((unsigned int)block[byte_index] * power) & 255u;
    return (float)((int)((scaled * 3u) >> 8u) - 1) * d;
}
";

pub const PTQ1_0_BLOCK_BYTES: usize = proxima_gguf::quant::ptq1_0::BLOCK_BYTES;
pub const PTQ1_0_BLOCK_ELEMENTS: usize = proxima_gguf::quant::ptq1_0::QK_PTQ1_0;

pub const FLOAT16_BLOCK_BYTES: usize = proxima_gguf::quant::f16::BLOCK_BYTES;
pub const FLOAT16_BLOCK_ELEMENTS: usize = proxima_gguf::quant::f16::QK_F16;
pub const BFLOAT16_BLOCK_BYTES: usize = proxima_gguf::quant::bf16::BLOCK_BYTES;
pub const BFLOAT16_BLOCK_ELEMENTS: usize = proxima_gguf::quant::bf16::QK_BF16;

/// Widens one `bfloat16` element to `float` by shifting it into the high 16
/// bits of a 32-bit word and reinterpreting — ports
/// `crate::msl::layout_render`'s `bf16_element` exactly. CUDA's own
/// `__nv_bfloat16` (`<cuda_bf16.h>`) is a native storage type on modern
/// architectures, but this crate targets no minimum compute capability yet,
/// so it stays on the same portable widen-by-shift every `sm_` generation
/// supports rather than pulling in a second half-precision header.
pub const BF16_UNPACK_CUDA: &str = "\
__device__ __forceinline__ float bf16_element(const unsigned char *block, unsigned int index) {
    (void)index;
    unsigned int bits = ((unsigned int)block[0] | ((unsigned int)block[1] << 8)) << 16u;
    return __uint_as_float(bits);
}
";

const UNGRANTED_FORM_KIND: &str = "unsupported_form";

/// The forms this target renders. `CachedAttention` is granted only where
/// `card_asm` holds, because its bodies are built on inline `mma.sync` and a
/// 32-lane sub-warp; the attention limits inside the form (sink, packed
/// operands, class) stay with the emitter and
/// [`cuda_cached_attention_class`]. Composes [`Executes`], the same subset
/// shape as `NumericPolicy::grants`; the driver's kind rejection and the
/// emitter's refusal arms both read this one value so admission cannot drift
/// between them.
#[must_use]
pub fn executes(target: &Target) -> Executes {
    let base = Executes::BASE
        .with(Form::BlockQuantize)
        .with(Form::MoeTopK)
        .with(Form::ReduceEpilogue);
    let forms = if target.card_asm {
        mma_contraction_grant(
            base.with(Form::CachedAttention)
                .with(Form::WholeAttention)
                .with_int8_dot(ActivationLimits {
                    max_reduction: staged_matvec::MAX_STAGED_REDUCTION,
                    output_total_max: u64::from(u32::MAX),
                }),
        )
    } else {
        base
    };
    forms.with_memory(DeviceMemory::Separate)
}

fn refusal_kind(refusal: Refusal) -> &'static str {
    match refusal {
        Refusal::Form(Form::CachedAttention) => "cached_attention_on_this_target",
        Refusal::Form(Form::WholeAttention) => "whole_attention_on_this_target",
        Refusal::Form(Form::GatedDeltaNet) => "gated_delta_net",
        Refusal::Form(Form::TopFractionSelect) => "top_fraction_select",
        Refusal::Form(Form::RoundBatchedReduce) => "round_batched_reduce",
        Refusal::Form(Form::CachedSoftmaxWeights) => "cached_softmax_weights",
        Refusal::Form(Form::AttentionSink) => "cached_attention_sink",
        Refusal::Form(Form::ElementwiseTwin) => "elementwise_twin",
        Refusal::Form(Form::Int8DotReduce) => "int8_dot_reduce",
        // both enums are non_exhaustive across the crate boundary
        _ => UNGRANTED_FORM_KIND,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CudaAttentionClass {
    Static,
    CachedBound,
}

pub(crate) fn cuda_cached_attention_class(kind: &BoundOpKind) -> Option<CudaAttentionClass> {
    let BoundOpKind::CachedAttention {
        operands,
        cached_key_rows,
        head_dim,
        rotary_dim,
        attention_sink,
        planes,
        ..
    } = kind
    else {
        return None;
    };
    if *attention_sink {
        return None;
    }
    if *planes == ScorePlanes::Whole {
        let fits = operands.len() == 8 && *cached_key_rows == 0 && rotary_dim == head_dim;
        return fits.then_some(CudaAttentionClass::Static);
    }
    let (static_operands, bound_operands) = if rotary_dim < head_dim {
        (11, 12)
    } else {
        (8, 9)
    };
    match operands.len() {
        count if count == static_operands => Some(CudaAttentionClass::Static),
        count if count == bound_operands && *cached_key_rows > 0 => {
            Some(CudaAttentionClass::CachedBound)
        }
        _ => None,
    }
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    reason = "test-only extractor: a missing shuffle IS the test failing"
)]
pub(crate) fn emitted_mask_argument(source: &str) -> &str {
    let call = source
        .split_once("_sync(")
        .expect("the kernel emits a shuffle")
        .1;
    call.split_once(',')
        .expect("the mask is the first argument")
        .0
        .trim()
}

#[cfg(test)]
mod device_scalar_tests;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use alloc::boxed::Box;
    use alloc::collections::BTreeMap;
    use alloc::vec;
    use alloc::vec::Vec;

    use proxima_numeric::DType;
    use proxima_tensor::{
        AxisTerm, Extent, IndexMap, Keep, Op, Reduce, ReduceInit, ScalarOp, append, bind, infer,
        map,
    };

    use super::*;
    #[cfg(feature = "metal-attn-split-decode")]
    use crate::msl::{CachedAttentionForm, cached_attention_form};
    use proxima_tensor::test_support::Lcg;

    fn no_packed() -> PackedOperands {
        BTreeMap::new()
    }

    fn attention_kind(
        operand_count: u32,
        cached_key_rows: u64,
        head_dim: u64,
        rotary_dim: u64,
    ) -> BoundOpKind {
        BoundOpKind::CachedAttention {
            operands: (0..operand_count)
                .map(|index| {
                    (
                        NodeId(index),
                        Layout {
                            base: 0,
                            strides: vec![1_i64].into(),
                        },
                        None,
                    )
                })
                .collect(),
            query_rows: 1,
            cached_key_rows,
            new_key_rows: 1,
            kv_heads: 1,
            query_groups: 8,
            head_dim,
            rotary_dim,
            scale: 1.0,
            cached_lower_inclusive: i64::MIN,
            new_upper_inclusive: 0,
            arithmetic: proxima_tensor::CachedAttentionArithmetic::OnlineF32,
            attention_sink: false,
            planes: proxima_tensor::bind::ScorePlanes::Paired,
        }
    }

    #[test]
    fn classifier_accepts_eight_operand_as_static() {
        let kind = attention_kind(8, 5, 256, 256);

        assert_eq!(
            cuda_cached_attention_class(&kind),
            Some(CudaAttentionClass::Static)
        );
    }

    #[test]
    fn classifier_accepts_nine_operand_nonzero_cached_as_cached_bound() {
        let kind = attention_kind(9, 5, 256, 256);

        assert_eq!(
            cuda_cached_attention_class(&kind),
            Some(CudaAttentionClass::CachedBound)
        );
    }

    #[test]
    fn classifier_declines_single_range_and_mismatched_pass_planes_and_non_attention() {
        let single_range = attention_kind(9, 0, 256, 256);
        let partial_rotary_without_pass_planes = attention_kind(8, 5, 256, 64);
        let unexpected_count = attention_kind(11, 5, 256, 256);
        let elementwise = elementwise_tanh_op(4).kind;

        assert_eq!(cuda_cached_attention_class(&single_range), None);
        assert_eq!(
            cuda_cached_attention_class(&partial_rotary_without_pass_planes),
            None
        );
        assert_eq!(cuda_cached_attention_class(&unexpected_count), None);
        assert_eq!(cuda_cached_attention_class(&elementwise), None);
    }

    #[test]
    fn executes_grants_cached_attention_only_to_a_card_asm_target() {
        let attention = attention_op_with(attention_kind(9, 5, 256, 256));

        assert_eq!(executes(&Target::CUDA).admit(&attention), Ok(()));
        assert_eq!(
            executes(&Target::HIP).admit(&attention),
            Err(Refusal::Form(Form::CachedAttention))
        );
    }

    #[test]
    fn executes_grants_int8_dot_reduce_only_to_a_card_asm_target_with_the_staged_matvec_limits() {
        let granted = executes(&Target::CUDA);

        assert!(granted.forms.contains(Form::Int8DotReduce));
        assert_eq!(
            granted.activation,
            Some(ActivationLimits {
                max_reduction: staged_matvec::MAX_STAGED_REDUCTION,
                output_total_max: u64::from(u32::MAX),
            })
        );
        assert!(!executes(&Target::HIP).forms.contains(Form::Int8DotReduce));
        assert_eq!(executes(&Target::HIP).activation, None);
    }

    #[test]
    fn executes_declares_separate_memory_on_both_card_asm_and_plain_targets() {
        assert_eq!(executes(&Target::CUDA).memory(), DeviceMemory::Separate);
        assert_eq!(executes(&Target::HIP).memory(), DeviceMemory::Separate);
    }

    #[test]
    fn executes_without_cached_attention_refuses_an_attention_graph_on_a_card_asm_target() {
        let attention = attention_op_with(attention_kind(9, 5, 256, 256));
        let control = executes(&Target::CUDA).without(Form::CachedAttention);

        assert_eq!(
            control.admit(&attention),
            Err(Refusal::Form(Form::CachedAttention))
        );
        assert_eq!(control.admit(&elementwise_tanh_op(4)), Ok(()));
    }

    fn whole_attention_op(rows: u64, heads: u64, head_dim: u64) -> BoundOp {
        let mut kind = attention_kind(8, 0, head_dim, head_dim);
        let BoundOpKind::CachedAttention {
            query_rows,
            new_key_rows,
            kv_heads,
            query_groups,
            new_upper_inclusive,
            planes,
            ..
        } = &mut kind
        else {
            unreachable!("attention_kind always builds a CachedAttention kind");
        };
        *query_rows = rows;
        *new_key_rows = rows;
        *kv_heads = heads;
        *query_groups = 1;
        *new_upper_inclusive = rows as i64;
        *planes = ScorePlanes::Whole;
        BoundOp {
            extents: vec![rows, heads, head_dim],
            ..attention_op_with(kind)
        }
    }

    #[test]
    fn executes_grants_whole_attention_only_to_a_card_asm_target() {
        let whole = whole_attention_op(1500, 6, 64);

        assert!(executes(&Target::CUDA).forms.contains(Form::WholeAttention));
        assert_eq!(executes(&Target::CUDA).admit(&whole), Ok(()));
        assert_eq!(
            executes(&Target::HIP).admit(&whole),
            Err(Refusal::Form(Form::WholeAttention))
        );
    }

    #[test]
    fn whole_attention_refusal_on_a_plain_target_names_the_cuda_emitter() {
        let refusal = emit_hip(&whole_attention_op(1500, 6, 64), &no_packed())
            .expect_err("hip has no attention body");

        assert!(matches!(
            refusal,
            EmitError::CudaUnsupportedOpKind {
                kind: "whole_attention_on_this_target",
                ..
            }
        ));
        assert!(refusal.to_string().contains("cuda emitter"), "{refusal}");
    }

    #[test]
    fn whole_attention_kernel_scores_one_head_dim_plane_with_no_odd_reads_and_no_ninth_operand() {
        let kernel = emit_cuda(
            &whole_attention_op(ATTENTION_TILE_MIN_ROWS - 1, 6, 64),
            &no_packed(),
        )
        .expect("whole attention emits");

        assert!(
            kernel
                .source
                .contains("constexpr long long pair_dim = head_dim;")
        );
        assert!(kernel.source.contains("partial += in0[qbase + pair] * (cached ? cached_key_at(in2, kbase + pair) : in4[kbase + pair]);"));
        for absent in ["in1[", "in5[", "in8", "pass_query[qpass"] {
            assert!(
                !kernel.source.contains(absent),
                "`{absent}` is dead text in a whole kernel"
            );
        }
        assert!(
            kernel
                .source
                .contains("constexpr long long cached_key_rows = 0LL;")
        );
        assert!(kernel.source.contains("expf(maximum - next_max)"));
        assert!(
            kernel
                .source
                .contains("__shfl_xor_sync(PROXIMA_ALL_LANES, partial, offset)")
        );
    }

    #[test]
    fn whole_attention_binds_eight_inputs_with_no_cached_len_slot() {
        let kernel = emit_cuda(&whole_attention_op(1500, 6, 64), &no_packed())
            .expect("whole attention emits");

        let mut expected: Vec<Binding> =
            (0..8).map(|index| Binding::Input(NodeId(index))).collect();
        expected.extend([Binding::Output(NodeId(9)), Binding::Uniforms]);
        assert_eq!(kernel.bindings, expected);
    }

    #[test]
    fn whole_and_paired_attention_never_share_an_entry_or_a_source() {
        let whole = emit_cuda(&whole_attention_op(8, 6, 64), &no_packed()).expect("whole emits");
        let mut paired_op = whole_attention_op(8, 6, 64);
        let BoundOpKind::CachedAttention { planes, .. } = &mut paired_op.kind else {
            unreachable!("whole_attention_op always builds a CachedAttention kind");
        };
        *planes = ScorePlanes::Paired;
        let paired = emit_cuda(&paired_op, &no_packed()).expect("paired emits");

        assert!(whole.entry.contains("_wp"), "{}", whole.entry);
        assert!(!paired.entry.contains("_wp"), "{}", paired.entry);
        assert_ne!(whole.source, paired.source);
        assert!(paired.source.contains("in1[qbase + pair]"));
    }

    #[test]
    fn whole_attention_below_the_tile_threshold_stays_one_block_per_vector() {
        let rows = ATTENTION_TILE_MIN_ROWS - 1;
        let kernel = emit_cuda(&whole_attention_op(rows, 8, 128), &no_packed())
            .expect("whole attention emits");

        assert!(!kernel.entry.contains("_tq"), "{}", kernel.entry);
        assert_eq!(kernel.grid.blocks(), rows * 8);
        assert_eq!(kernel.grid.block_width(), Some(ATTENTION_WARPS * WARP_SIZE));
        assert!(
            kernel.prologue.is_empty(),
            "a whole bind has no split or merge dispatch"
        );
    }

    const SPLIT_DEVICE: EmitDevice = EmitDevice {
        multiprocessors: 36,
    };

    fn whole_attention_over_keys(rows: u64, keys: u64, heads: u64, head_dim: u64) -> BoundOp {
        let mut op = whole_attention_op(rows, heads, head_dim);
        let BoundOpKind::CachedAttention {
            new_key_rows,
            new_upper_inclusive,
            ..
        } = &mut op.kind
        else {
            unreachable!("whole_attention_op always builds a CachedAttention kind");
        };
        *new_key_rows = keys;
        *new_upper_inclusive = keys as i64;
        op
    }

    #[test]
    fn whole_attention_below_the_tile_threshold_splits_its_keys_on_a_known_device() {
        for (rows, keys, heads, head_dim) in [(1, 1500, 6, 64), (3, 211, 3, 40)] {
            let op = whole_attention_over_keys(rows, keys, heads, head_dim);

            let kernel =
                emit_cuda_on_device(&op, &no_packed(), NumericPolicy::default(), SPLIT_DEVICE)
                    .expect("whole attention emits");
            let unsplit =
                emit_cuda(&op, &no_packed()).expect("whole attention emits for an unknown device");

            assert_eq!(
                kernel.prologue.len(),
                1,
                "{rows}x{keys}: a known device splits the key range"
            );
            assert!(
                kernel.entry.contains("_wp") && kernel.entry.contains("_sk"),
                "{}",
                kernel.entry
            );
            assert!(
                unsplit.prologue.is_empty(),
                "an unknown device keeps one block per vector"
            );
            let partial = &kernel.prologue[0];
            assert!(
                partial.entry.contains("_wp") && partial.entry.ends_with("_split"),
                "{}",
                partial.entry
            );
            for absent in ["in1[", "in5[", "in8", "pass_query[qpass", "@"] {
                assert!(
                    !partial.source.contains(absent),
                    "`{absent}` is dead text in a whole partial pass"
                );
            }
            assert!(partial.source.contains("partial += in0[qbase + pair] * (cached ? cached_key_at(in2, kbase + pair) : in4[kbase + pair]);"));
            assert!(
                partial
                    .source
                    .contains("constexpr long long min_chunk_keys = 16LL;")
            );
            assert!(kernel.source.contains("* __restrict__ partials"));
        }
    }

    #[test]
    fn whole_attention_split_chunks_follow_keys_rows_heads_and_the_device_width() {
        let one_chunk = whole_attention_over_keys(1, 16, 6, 64);
        let encoder = whole_attention_over_keys(1, 1500, 6, 64);
        let tiled = whole_attention_over_keys(ATTENTION_TILE_MIN_ROWS, 1500, 6, 64);

        assert_eq!(
            split_chunks(&one_chunk.kind, SPLIT_DEVICE),
            None,
            "one chunk of keys needs no split"
        );
        assert_eq!(
            split_chunks(&encoder.kind, SPLIT_DEVICE),
            Some(24),
            "36 multiprocessors x 4 waves over 6 vectors"
        );
        assert_eq!(
            split_chunks(&encoder.kind, EmitDevice::default()),
            None,
            "an unknown device keeps one block per vector"
        );
        assert_eq!(
            split_chunks(&tiled.kind, SPLIT_DEVICE),
            None,
            "the tiled body owns every row from the tile threshold up"
        );
    }

    #[test]
    fn paired_decode_split_pass_keeps_the_odd_plane_and_the_pass_triple_reads() {
        let kind = attention_kind(9, 512, 128, 128);
        let op = BoundOp {
            extents: vec![1, 1, 8, 128],
            ..attention_op_with(kind)
        };

        let kernel = emit_cuda_on_device(&op, &no_packed(), NumericPolicy::default(), SPLIT_DEVICE)
            .expect("paired decode emits");

        let partial = &kernel.prologue[0];
        for present in [
            "constexpr long long min_chunk_keys = 16LL;",
            "partial += in1[qbase + pair] * (cached ? cached_key_at(in3, kbase + pair) : in5[kbase + pair]);",
            "partial += pass_query[qpass + column] * (cached ? pass_cached_key[kpass + column] : pass_new_key[kpass + column]);",
        ] {
            assert!(partial.source.contains(present), "missing `{present}`");
        }
        assert!(
            !partial.source.contains('@'),
            "a template marker leaked into the paired partial pass"
        );
    }

    #[test]
    fn whole_attention_above_the_tile_threshold_stages_k_and_v_tiles_once_per_row_tile() {
        let rows = 1500;
        let kernel = emit_cuda(&whole_attention_op(rows, 6, 64), &no_packed())
            .expect("whole attention emits");

        assert!(
            kernel.entry.contains("_wp") && kernel.entry.contains("_tq32"),
            "{}",
            kernel.entry
        );
        assert!(kernel.source.contains("constexpr int tile_rows = 32;"));
        assert_eq!(kernel.grid.blocks(), rows.div_ceil(32) * 6);
        assert_eq!(kernel.grid.block_width(), Some(ATTENTION_WARPS * WARP_SIZE));
        assert!(
            kernel.prologue.is_empty(),
            "a whole bind has no split or merge dispatch"
        );
        for present in [
            "tile_stage[key_tile * key_stride + 64]",
            "constexpr int dim_chunks = 16;",
            "constexpr int key_stride = 68;",
        ] {
            assert!(
                kernel.source.contains(present),
                "`{present}` derives from the bound head_dim 64"
            );
        }
        for absent in ["in1[", "in5[", "in8", "pass_query[pass_base +", "mma", "@"] {
            assert!(
                !kernel.source.contains(absent),
                "`{absent}` has no place in a 64-wide tiled whole kernel"
            );
        }
        let body = crate::cuda_cached_attention_tiled::tiled_attention_body(
            &whole_attention_op(rows, 6, 64).kind,
        );
        assert!(
            !body.contains("128"),
            "the tiled body derives its width from the op, no literal lane width"
        );
        assert!(kernel.source.ends_with(&body));
    }

    #[test]
    fn whole_attention_off_the_tiled_widths_stays_per_row_above_the_threshold() {
        for head_dim in [132, 38] {
            let kernel = emit_cuda(&whole_attention_op(64, 6, head_dim), &no_packed())
                .expect("whole attention emits");

            assert!(
                !kernel.entry.contains("_tq"),
                "head_dim {head_dim}: {}",
                kernel.entry
            );
        }
    }

    #[test]
    fn whole_attention_at_an_mma_width_takes_the_tensor_core_body_under_a_quantizing_policy() {
        let policy = NumericPolicy::bit_exact().with_activation_quantization(true);
        let kernel = emit_cuda_with_policy(&whole_attention_op(64, 6, 64), &no_packed(), policy)
            .expect("whole attention emits");

        assert!(kernel.entry.contains("_tq32_mma"), "{}", kernel.entry);
        assert!(kernel.source.contains("mma_m16n8k8"));
    }

    #[test]
    fn whole_attention_at_an_mma_width_takes_the_tensor_core_body_under_input_rounding() {
        let policy = NumericPolicy::llama_relaxed().with_input_rounding(true);
        let kernel = emit_cuda_with_policy(&whole_attention_op(64, 6, 64), &no_packed(), policy)
            .expect("whole attention emits");

        assert!(kernel.entry.contains("_tq32_mma"), "{}", kernel.entry);
    }

    #[test]
    fn whole_attention_at_an_mma_width_keeps_the_scalar_tiled_body_under_plain_llama_relaxed() {
        let kernel = emit_cuda_with_policy(
            &whole_attention_op(64, 6, 64),
            &no_packed(),
            NumericPolicy::llama_relaxed(),
        )
        .expect("whole attention emits");

        assert!(
            kernel.entry.contains("_tq32") && !kernel.entry.contains("_mma"),
            "{}",
            kernel.entry
        );
    }

    #[test]
    fn whole_attention_off_the_mma_widths_keeps_the_scalar_tiled_body_under_a_quantizing_policy() {
        let policy = NumericPolicy::bit_exact().with_activation_quantization(true);
        let kernel = emit_cuda_with_policy(&whole_attention_op(64, 6, 36), &no_packed(), policy)
            .expect("whole attention emits");

        assert!(
            kernel.entry.contains("_tq32") && !kernel.entry.contains("_mma"),
            "{}",
            kernel.entry
        );
    }

    #[test]
    fn whole_attention_under_the_bit_exact_policy_keeps_the_scalar_tiled_body() {
        let kernel = emit_cuda_with_policy(
            &whole_attention_op(64, 6, 64),
            &no_packed(),
            NumericPolicy::bit_exact(),
        )
        .expect("whole attention emits");

        assert!(
            kernel.entry.contains("_tq32") && !kernel.entry.contains("_mma"),
            "{}",
            kernel.entry
        );
    }

    #[test]
    fn paired_attention_at_the_full_lane_width_renders_the_tiled_body_byte_for_byte_as_before() {
        let mut kind = attention_kind(8, 0, 128, 128);
        let BoundOpKind::CachedAttention {
            query_rows,
            new_key_rows,
            query_groups,
            ..
        } = &mut kind
        else {
            unreachable!("attention_kind always builds a CachedAttention kind");
        };
        *query_rows = ATTENTION_TILE_MIN_ROWS * 4;
        *new_key_rows = ATTENTION_TILE_MIN_ROWS * 4;
        *query_groups = 2;
        let before = include_str!("cuda_cached_attention_tiled_paired_128.cu");

        assert_eq!(
            crate::cuda_cached_attention_tiled::tiled_attention_body(&kind),
            before
        );
        let op = BoundOp {
            extents: vec![64, 1, 2, 128],
            ..attention_op_with(kind)
        };
        let kernel = emit_cuda(&op, &no_packed()).expect("paired emits");
        assert!(
            kernel.entry.contains("_tq16") && !kernel.entry.contains("_wp"),
            "{}",
            kernel.entry
        );
        assert!(
            kernel.source.ends_with(before),
            "the emitted paired kernel carries the pre-derivation body verbatim"
        );
    }

    #[test]
    fn whole_attention_over_a_cached_range_or_a_ninth_operand_is_refused_naming_the_cuda_emitter() {
        let mut cached = whole_attention_op(16, 6, 64);
        let BoundOpKind::CachedAttention {
            cached_key_rows, ..
        } = &mut cached.kind
        else {
            unreachable!("whole_attention_op always builds a CachedAttention kind");
        };
        *cached_key_rows = 4;
        let mut ninth = whole_attention_op(16, 6, 64);
        let BoundOpKind::CachedAttention { operands, .. } = &mut ninth.kind else {
            unreachable!("whole_attention_op always builds a CachedAttention kind");
        };
        operands.push(operands[0].clone());

        for op in [cached, ninth] {
            assert_eq!(cuda_cached_attention_class(&op.kind), None);
            let refusal =
                emit_cuda(&op, &no_packed()).expect_err("the renderer reads no cached range");
            assert!(matches!(
                refusal,
                EmitError::CudaUnsupportedOpKind {
                    kind: "cached_attention_whole_planes",
                    ..
                }
            ));
            assert!(refusal.to_string().contains("cuda emitter"), "{refusal}");
        }
    }

    #[test]
    fn executes_refuses_the_forms_cuda_never_renders_with_their_emit_kind_strings() {
        assert!(!executes(&Target::CUDA).forms.contains(Form::GatedDeltaNet));
        assert_eq!(
            refusal_kind(Refusal::Form(Form::GatedDeltaNet)),
            "gated_delta_net"
        );
        assert_eq!(
            refusal_kind(Refusal::Form(Form::TopFractionSelect)),
            "top_fraction_select"
        );
        assert_eq!(
            refusal_kind(Refusal::Form(Form::RoundBatchedReduce)),
            "round_batched_reduce"
        );
        assert_eq!(
            refusal_kind(Refusal::Form(Form::CachedSoftmaxWeights)),
            "cached_softmax_weights"
        );
        assert_eq!(
            refusal_kind(Refusal::Form(Form::ElementwiseTwin)),
            "elementwise_twin"
        );
    }

    #[test]
    fn classifier_accepts_partial_rotary_with_pass_planes() {
        assert_eq!(
            cuda_cached_attention_class(&attention_kind(11, 5, 256, 64)),
            Some(CudaAttentionClass::Static)
        );
        assert_eq!(
            cuda_cached_attention_class(&attention_kind(12, 5, 256, 64)),
            Some(CudaAttentionClass::CachedBound)
        );
    }

    #[test]
    fn partial_rotary_kernel_reads_the_pass_planes_after_the_cached_len_slot() {
        let op = attention_op_with(attention_kind(12, 5, 256, 64));

        let kernel = emit_cuda(&op, &no_packed()).expect("partial rotary two-range form emits");

        assert!(kernel.source.contains("pass_query = in9"));
        assert!(kernel.source.contains("pass_cached_key = in10"));
        assert!(kernel.source.contains("pass_new_key = in11"));
        assert!(
            kernel
                .source
                .contains("constexpr long long pass_dim = head_dim - rotary_dim")
        );
    }

    #[test]
    fn entry_name_differs_when_rotary_dim_differs() {
        let full = attention_op_with(attention_kind(9, 32, 256, 256));
        let partial = attention_op_with(attention_kind(12, 32, 256, 64));

        let full_kernel = emit_cuda(&full, &no_packed()).expect("full rotary emits");
        let partial_kernel = emit_cuda(&partial, &no_packed()).expect("partial rotary emits");

        assert_ne!(full_kernel.entry, partial_kernel.entry);
    }

    fn attention_op_with(kind: BoundOpKind) -> BoundOp {
        BoundOp {
            node: NodeId(9),
            dtype: DType::FLOAT32,
            extents: vec![1, 1, 8, 256],
            kind,
        }
    }

    #[test]
    fn cached_bound_kernel_bindings_are_nine_inputs_output_uniforms() {
        let cached = attention_op_with(attention_kind(9, 5, 256, 256));
        let static_op = attention_op_with(attention_kind(8, 5, 256, 256));

        let cached_kernel = emit_cuda(&cached, &no_packed()).expect("two-range form emits");
        let static_kernel = emit_cuda(&static_op, &no_packed()).expect("static form emits");

        let inputs = |count: u32| -> Vec<Binding> {
            (0..count)
                .map(|index| Binding::Input(NodeId(index)))
                .collect()
        };
        let mut nine = inputs(9);
        nine.extend([Binding::Output(NodeId(9)), Binding::Uniforms]);
        let mut eight = inputs(8);
        eight.extend([Binding::Output(NodeId(9)), Binding::Uniforms]);
        assert_eq!(cached_kernel.bindings, nine);
        assert_eq!(static_kernel.bindings, eight);
    }

    #[test]
    fn cached_bound_entry_name_is_independent_of_bucket_capacity() {
        let bucket_32 = attention_op_with(attention_kind(9, 32, 256, 256));
        let bucket_64 = attention_op_with(attention_kind(9, 64, 256, 256));

        let kernel_32 = emit_cuda(&bucket_32, &no_packed()).expect("bucket 32 emits");
        let kernel_64 = emit_cuda(&bucket_64, &no_packed()).expect("bucket 64 emits");

        assert_eq!(kernel_32.entry, kernel_64.entry);
        assert_eq!(kernel_32.source, kernel_64.source);
    }

    #[test]
    fn entry_name_differs_when_head_dim_differs() {
        let head_64 = attention_op_with(attention_kind(9, 32, 64, 64));
        let head_256 = attention_op_with(attention_kind(9, 32, 256, 256));

        let kernel_64 = emit_cuda(&head_64, &no_packed()).expect("head 64 emits");
        let kernel_256 = emit_cuda(&head_256, &no_packed()).expect("head 256 emits");

        assert_ne!(kernel_64.entry, kernel_256.entry);
    }

    #[test]
    fn cached_bound_uniforms_hold_total_rows() {
        let mut kind = attention_kind(9, 5, 256, 256);
        let BoundOpKind::CachedAttention { query_rows, .. } = &mut kind else {
            unreachable!("attention_kind always builds a CachedAttention kind");
        };
        *query_rows = 3;
        let op = attention_op_with(kind);

        let bytes = pack_cuda_uniforms(&op).expect("uniforms pack");
        let total = i64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));

        assert_eq!(total, 3 * 8);
        assert_eq!(
            bytes.len(),
            32,
            "a multi-row form also carries its row bounds"
        );
    }

    /// The card-C spelling is derived from the numeric layout, not hand-written
    /// beside it: a 64-bit signed integer is `long long` on every card-C target,
    /// while a bare `long` would be 32 bits under LLP64.
    #[test]
    fn the_uniform_word_is_a_fixed_width_sixty_four_bit_integer() {
        for target in [Target::CUDA, Target::HIP, Target::hip_wave(32)] {
            let word = target
                .word_layout()
                .expect("the default word names a layout");
            assert_eq!(word.width(), 64);
            assert!(word.is_integer());
            assert!(word.is_signed_integer());
            assert_eq!(word.width() as usize / 8, core::mem::size_of::<i64>());
            assert_eq!(card_c_integer(&word), Some("long long"));
            assert_eq!(word_c(&target), Ok("long long"));
            assert_eq!(word_bytes(&target), Ok(8));
        }
    }

    /// A word name no layout answers to is a typed error at the first emit, not a panic.
    #[test]
    fn an_unknown_uniform_word_is_a_typed_error() {
        let target = Target {
            word: "no_such_layout",
            ..Target::CUDA
        };

        assert_eq!(
            word_c(&target),
            Err(EmitError::CudaUnsupportedWord {
                name: "no_such_layout"
            })
        );
    }

    /// The host packer and the device struct are two views of one numeric word:
    /// every field is [`Target::word`] on the host and [`word_c`] on the device, so the
    /// packed byte length is the struct's word count times the word width.
    /// `long` would satisfy neither side: under LLP64 it is four bytes while the
    /// packer writes eight, which is the shifted-field failure this pins.
    #[test]
    fn every_uniform_struct_is_the_numeric_word_and_matches_the_pack() {
        let ops = vec![
            ("leaf", leaf_iota_op(8)),
            ("elementwise", elementwise_tanh_op(8)),
            ("reduce", matmul_reduce_op(4, 16, ScalarOp::Add)),
            ("scan", scan_op(8)),
            ("gather", embedding_lookup_op(50_000, 8, 4)),
            ("moe", moe_top_k_op(32, 8, false)),
            (
                "attention",
                attention_op_with(attention_kind(9, 5, 256, 256)),
            ),
        ];

        type DialectEmitter = fn(&BoundOp, &PackedOperands) -> Result<CudaKernel, EmitError>;
        let dialects: [(&str, DialectEmitter); 2] = [("cuda", emit_cuda), ("hip", emit_hip)];
        #[cfg(feature = "reduce-epilogue-fusion")]
        let ops = {
            let mut ops = ops;
            ops.push(("broadcast", row_sum_plus_bias_op(4, 16)));
            ops
        };
        let quantize =
            emit_q8_1_quantize(NodeId(0), NodeId(1), 32).expect("the q8_1 prologue emits");
        assert_no_host_width_long(&quantize.source)
            .expect("the q8_1 prologue carries the 64-bit word");
        assert!(quantize.source.contains("const long long *u"));

        for (dialect, emit) in dialects {
            for (name, op) in &ops {
                // HIP's renderer refuses cached attention by name; the form
                // belongs to the CUDA lane until a HIP attention body exists.
                if dialect == "hip" && matches!(op.kind, BoundOpKind::CachedAttention { .. }) {
                    continue;
                }
                let kernel = emit(op, &no_packed()).expect("the op emits");
                let packed = pack_cuda_uniforms(op).expect("the op packs");
                let words = check_uniform_abi(&kernel, &packed)
                    .unwrap_or_else(|error| panic!("{dialect}/{name}: {error}"));
                assert!(words > 0, "{dialect}/{name}: no uniform word");
            }
        }
    }

    fn multi_row_attention_op(rows: u64) -> BoundOp {
        let mut kind = attention_kind(9, 5, 256, 256);
        let BoundOpKind::CachedAttention {
            query_rows,
            new_key_rows,
            new_upper_inclusive,
            ..
        } = &mut kind
        else {
            unreachable!("attention_kind always builds a CachedAttention kind");
        };
        *query_rows = rows;
        *new_key_rows = rows;
        *new_upper_inclusive = 0;
        attention_op_with(kind)
    }

    #[test]
    fn multi_row_kernel_text_is_independent_of_the_chunk_width() {
        let wide = multi_row_attention_op(512);
        let tail = multi_row_attention_op(277);

        let wide_kernel = emit_cuda(&wide, &no_packed()).expect("512 rows emit");
        let tail_kernel = emit_cuda(&tail, &no_packed()).expect("277 rows emit");

        assert_eq!(wide_kernel.entry, tail_kernel.entry);
        assert_eq!(wide_kernel.source, tail_kernel.source);
        assert_ne!(
            pack_cuda_uniforms(&wide).expect("wide packs"),
            pack_cuda_uniforms(&tail).expect("tail packs"),
            "the width reaches the kernel through its uniforms"
        );
    }

    #[test]
    fn single_row_kernel_keeps_its_bounds_as_constants() {
        let kernel = emit_cuda(
            &attention_op_with(attention_kind(9, 5, 256, 256)),
            &no_packed(),
        )
        .expect("decode form emits");

        assert!(
            kernel
                .source
                .contains("constexpr long long new_key_rows = 1LL;")
        );
    }

    #[test]
    fn cached_bound_source_reads_cached_len_and_rescales_online_softmax() {
        let op = attention_op_with(attention_kind(9, 5, 256, 256));

        let kernel = emit_cuda(&op, &no_packed()).expect("two-range form emits");

        assert!(kernel.source.contains("(long long)in8[0]"));
        assert!(kernel.source.contains("expf(maximum - next_max)"));
        assert!(
            kernel
                .source
                .contains("weighted[local_dimension] * rescale")
        );
        assert!(
            kernel
                .source
                .contains("__shfl_xor_sync(PROXIMA_ALL_LANES, partial, offset)")
        );
    }

    /// One attention vector is one block of `ATTENTION_WARPS` warps, each on a
    /// strided share of the keys, merged through shared memory.
    #[test]
    fn cached_attention_gives_each_vector_a_block_of_warps_that_merge_softmax_state() {
        let op = attention_op_with(attention_kind(9, 5, 256, 256));
        let kernel = emit_cuda(&op, &no_packed()).expect("two-range form emits");
        let bytes = pack_cuda_uniforms(&op).expect("uniforms pack");
        let vectors = i64::from_le_bytes(bytes.as_slice().try_into().expect("8 bytes")) as u64;

        assert!(vectors > 0);
        assert_eq!(kernel.grid.block_width(), Some(ATTENTION_WARPS * WARP_SIZE));
        assert_eq!(kernel.grid.threads(), vectors * ATTENTION_WARPS * WARP_SIZE);
        assert_eq!(kernel.grid.blocks(), vectors);
        assert!(kernel.source.contains("constexpr int warps = 4;"));
        assert!(kernel.source.contains("key += warps"));
        assert!(kernel.source.contains("__syncthreads();"));
        assert!(
            kernel
                .source
                .contains("shared_weighted[source * head_dim + dimension]")
        );
    }

    #[cfg(feature = "metal-attn-split-decode")]
    #[test]
    fn classifier_does_not_follow_metal_form_selection() {
        let kind = attention_kind(9, 32, 256, 256);
        let metal_form = cached_attention_form(&kind, NumericPolicy::llama_relaxed());

        assert!(
            matches!(
                metal_form,
                Some(CachedAttentionForm::TwoRangeDecodeSplit { .. })
            ),
            "control needs metal to select DecodeSplit, got {metal_form:?}"
        );
        assert_eq!(
            cuda_cached_attention_class(&kind),
            Some(CudaAttentionClass::CachedBound)
        );
    }

    fn leaf_iota_op(extent: u32) -> BoundOp {
        let program = vec![Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(extent),
        }];
        let shapes = infer(&program, &[]).expect("leaf shape inference succeeds");
        bind(
            &program,
            &shapes,
            &[NodeId(0)],
            proxima_numeric::NumericPolicy::default(),
        )
        .expect("leaf binding succeeds")
        .pop()
        .expect("one leaf bound op")
    }

    fn elementwise_tanh_op(extent: u32) -> BoundOp {
        let mut program = Vec::new();
        let source = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(extent)],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Tanh,
                operands: vec![(source, IndexMap::Affine(map::projection(1, &[0])))],
                name: None,
            },
        );
        let shapes = infer(&program, &[]).expect("infer succeeds");
        let bound = bind(
            &program,
            &shapes,
            &[NodeId((program.len() - 1) as u32)],
            proxima_numeric::NumericPolicy::default(),
        )
        .expect("bind succeeds");
        bound.into_iter().next().expect("one bound op")
    }

    #[test]
    fn zero_extent_elementwise_is_idle() {
        let empty = elementwise_tanh_op(0);
        assert_eq!(empty.output_len(), 0);
        assert!(
            !empty.launches(),
            "zero extent is a valid empty tensor, not a launch"
        );
        let kernel = emit_cuda(&empty, &no_packed()).expect("emit succeeds");
        assert!(
            kernel.grid.is_idle(),
            "an empty tensor is an idle grid, never a zero-thread launch"
        );
        let live = elementwise_tanh_op(8);
        assert_eq!(live.output_len(), 8);
        assert!(live.launches());
        let live_kernel = emit_cuda(&live, &no_packed()).expect("emit succeeds");
        assert!(!live_kernel.grid.is_idle());
    }

    #[test]
    fn zero_extent_staged_matvec_is_idle() {
        let (bound, weight) = q4_0_matvec_op(0, 64, true);
        assert!(
            !bound.launches(),
            "an empty output row set dispatches nothing"
        );
        let packed = q4_0_packed(weight);
        let policy = NumericPolicy::default().with_activation_quantization(true);
        let quantized = operand_codecs(&bound, &packed);
        let plan = staged_matvec_plan(Target::CUDA, &bound, &quantized, policy, EmitDevice::default())
            .expect("the empty shape still takes the staged plan");
        assert_eq!(
            staged_matvec_threads(&bound, &plan),
            0,
            "this is the zero the old arm emitted for a live op"
        );
        let kernel = emit_cuda_with_policy(&bound, &packed, policy)
            .expect("an empty staged matvec still emits");
        assert!(
            kernel.grid.is_idle(),
            "the staged arm must not emit threads: 0"
        );
    }

    #[test]
    fn refitting_a_live_staged_matvec_onto_an_empty_one_clears_its_launch_and_prologue() {
        let policy = NumericPolicy::default().with_activation_quantization(true);
        let (live, weight) = q4_0_matvec_op(8, 8192, true);
        let mut kernel =
            emit_cuda_with_policy(&live, &q4_0_packed(weight), policy).expect("the live op emits");
        assert!(!kernel.grid.is_idle());
        assert_eq!(kernel.prologue.len(), 1, "the scratch prepass is emitted");
        let (empty, empty_weight) = q4_0_matvec_op(0, 8192, true);
        refit_grid(
            &mut kernel,
            &empty,
            &q4_0_packed(empty_weight),
            policy,
            EmitDevice::default(),
        )
        .expect("the empty refit succeeds");
        assert!(kernel.grid.is_idle());
        assert!(kernel.prologue.is_empty(), "an idle op launches no prepass");
        assert!(kernel.extra_outputs.is_empty());
    }

    #[test]
    fn zero_thread_launch_is_a_named_error() {
        assert_eq!(
            CudaGridSpec::launch(NodeId(7), 0, Some(64), "keep::reduce fold"),
            Err(EmitError::ZeroThreadLaunch {
                node: NodeId(7),
                kind: "keep::reduce fold",
            })
        );
    }

    #[test]
    fn elementwise_chain_emits_cuda_with_the_expected_shape() {
        let bound = elementwise_tanh_op(8);
        let kernel = emit_cuda(&bound, &no_packed()).expect("emit succeeds");
        assert!(kernel.source.contains("extern \"C\" __global__"));
        assert!(kernel.source.contains("tanhf("));
        assert_eq!(kernel.bindings.len(), 3);
        assert_eq!(kernel.grid.threads(), 8);
        assert!(kernel.grid.block_width().is_none());
    }

    #[test]
    fn leaf_iota_and_constant_emit_a_uniform_fill_kernel() {
        for leaf in [
            Op::Iota {
                dtype: DType::FLOAT32,
                extent: Extent::Static(8),
            },
            Op::Constant {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(8)],
                value: 0.25,
            },
        ] {
            let program = vec![leaf];
            let shapes = infer(&program, &[]).expect("leaf shape inference succeeds");
            let bound = bind(
                &program,
                &shapes,
                &[NodeId(0)],
                proxima_numeric::NumericPolicy::default(),
            )
            .expect("leaf binding succeeds")
            .pop()
            .expect("one leaf bound op");
            let kernel = emit_cuda(&bound, &no_packed()).expect("leaf emits");
            assert_eq!(
                kernel.bindings,
                vec![Binding::Output(NodeId(0)), Binding::Uniforms]
            );
            assert!(kernel.source.contains("u.total_elements"));
            assert_eq!(pack_cuda_uniforms(&bound).expect("leaf packs").len(), 8);
        }
    }

    fn moe_top_k_op(expert_count: u64, top_k: u64, stacked: bool) -> BoundOp {
        let nodes = |start: u32| {
            (0..top_k as u32)
                .map(|index| NodeId(start + index))
                .collect()
        };
        BoundOp {
            node: NodeId(100),
            dtype: DType::FLOAT32,
            extents: vec![5],
            kind: BoundOpKind::MoeTopK {
                operands: vec![(
                    NodeId(1),
                    Layout {
                        base: 0,
                        strides: vec![expert_count as i64, 1].into(),
                    },
                    None,
                )],
                weighting: proxima_tensor::MoeWeighting::ShiftedExponential,
                expert_count,
                top_k,
                routes: nodes(100),
                weights: nodes(200),
                weight_total: NodeId(300),
                stacked: stacked.then_some((NodeId(400), NodeId(401))),
            },
        }
    }

    #[test]
    fn moe_topk_emits_one_block_per_token_with_warp_shuffle_reduction_and_extra_outputs() {
        let bound = moe_top_k_op(32, 8, false);

        let kernel = emit_cuda(&bound, &no_packed()).expect("a 32 expert router emits");

        assert_eq!(kernel.grid.block_width(), Some(32));
        assert_eq!(kernel.grid.threads(), 5 * 32);
        assert_eq!(kernel.grid.blocks(), 5);
        assert_eq!(
            kernel.bindings,
            vec![
                Binding::Input(NodeId(1)),
                Binding::Output(NodeId(100)),
                Binding::Uniforms
            ]
        );
        assert_eq!(kernel.extra_outputs.len(), 16);
        assert!(kernel.extra_outputs.iter().all(|(_, length)| *length == 5));
        assert!(kernel.source.contains("__shfl_xor_sync"));
        assert!(
            kernel
                .source
                .contains("masked == max_value && tid < expert_count")
        );
        assert!(kernel.source.contains("float* __restrict__ extra15"));
        assert!(!kernel.source.contains("extra16"));
        assert_eq!(pack_cuda_uniforms(&bound).expect("moe packs").len(), 8);
    }

    #[test]
    fn moe_topk_pads_a_non_warp_multiple_expert_count_to_whole_warps_and_appends_stacked_outputs() {
        let kernel = emit_cuda(&moe_top_k_op(40, 6, true), &no_packed())
            .expect("a 40 expert stacked router emits");

        assert_eq!(kernel.grid.block_width(), Some(64));
        assert_eq!(kernel.grid.threads(), 5 * 64);
        assert_eq!(kernel.extra_outputs.len(), 12 + 2);
        assert_eq!(kernel.extra_outputs[12], (NodeId(400), 30));
        assert!(kernel.source.contains("stacked_weights"));
    }

    fn selected_score_top_k_op(expert_count: u64, top_k: u64) -> BoundOp {
        let mut bound = moe_top_k_op(expert_count, top_k, false);
        if let BoundOpKind::MoeTopK {
            operands,
            weighting,
            ..
        } = &mut bound.kind
        {
            operands.push((
                NodeId(2),
                Layout {
                    base: 0,
                    strides: vec![expert_count as i64, 1].into(),
                },
                None,
            ));
            *weighting = proxima_tensor::MoeWeighting::SelectedScore;
        }
        bound
    }

    #[test]
    fn moe_topk_selected_score_weighting_reads_the_unbiased_scores_and_sums_them_over_the_tied_lanes()
     {
        let kernel = emit_cuda(&selected_score_top_k_op(256, 6), &no_packed())
            .expect("a 256 expert sigmoid router emits");

        assert_eq!(
            kernel.bindings,
            vec![
                Binding::Input(NodeId(1)),
                Binding::Input(NodeId(2)),
                Binding::Output(NodeId(100)),
                Binding::Uniforms
            ]
        );
        assert!(
            kernel
                .source
                .contains("const float* __restrict__ weight_scores")
        );
        assert!(kernel.source.contains("warp_weight[warp_id] = lane_weight"));
        assert!(!kernel.source.contains("expf(max_value - max0)"));
        let softmax = emit_cuda(&moe_top_k_op(256, 6, false), &no_packed())
            .expect("a 256 expert softmax router emits");
        assert!(softmax.source.contains("expf(max_value - max0)"));
        assert!(!softmax.source.contains("weight_scores"));
    }

    #[test]
    fn moe_topk_wider_than_one_block_is_refused_with_a_typed_error() {
        let refused = emit_cuda(&moe_top_k_op(1056, 8, false), &no_packed());

        assert!(
            matches!(refused, Err(EmitError::WideGridUnsupported { node, .. }) if node == NodeId(100)),
            "expected WideGridUnsupported, got {refused:?}"
        );
    }

    #[test]
    fn same_structure_different_extents_yield_identical_source() {
        let small = emit_cuda(&elementwise_tanh_op(4), &no_packed()).expect("emit succeeds");
        let large = emit_cuda(&elementwise_tanh_op(4096), &no_packed()).expect("emit succeeds");
        assert_eq!(small.source, large.source);
        assert_ne!(small.grid.threads(), large.grid.threads());
    }

    #[cfg(feature = "reduce-epilogue-fusion")]
    #[test]
    fn emit_text_equal_across_kv_extents() {
        let short = emit_cuda(&row_sum_plus_bias_op(4, 8), &no_packed()).expect("emit succeeds");
        let long = emit_cuda(&row_sum_plus_bias_op(4, 16), &no_packed()).expect("emit succeeds");
        assert_eq!(short.source, long.source);
        assert_eq!(short.entry, long.entry);
    }

    #[test]
    fn reuse_matches_fresh_emit_for_every_op() {
        let pairs = [
            (elementwise_tanh_op(4), elementwise_tanh_op(4096)),
            (scan_op(8), scan_op(64)),
        ];
        #[cfg(feature = "reduce-epilogue-fusion")]
        let pairs = pairs
            .into_iter()
            .chain([(row_sum_plus_bias_op(4, 8), row_sum_plus_bias_op(4, 16))])
            .collect::<Vec<_>>();
        for (previous, resolved) in pairs {
            let previous_kernel = emit_cuda(&previous, &no_packed()).expect("emit succeeds");
            let (kernels, reused) = emit_cuda_reusing(
                core::slice::from_ref(&previous),
                vec![previous_kernel],
                core::slice::from_ref(&resolved),
                &no_packed(),
                NumericPolicy::default(),
                EmitDevice::default(),
            )
            .expect("reuse succeeds");
            let fresh = emit_cuda(&resolved, &no_packed()).expect("emit succeeds");
            assert_eq!(reused, 1, "extent-only change must reuse the kernel");
            assert_eq!(kernels, vec![fresh]);
        }
    }

    #[test]
    fn reuse_refuses_a_kind_change_at_the_same_node() {
        let previous = matmul_reduce_op(4, 8, ScalarOp::Add);
        let resolved = matmul_reduce_op(4, 8, ScalarOp::Maximum);
        let previous_kernel = emit_cuda(&previous, &no_packed()).expect("emit succeeds");
        let (kernels, reused) = emit_cuda_reusing(
            core::slice::from_ref(&previous),
            vec![previous_kernel],
            core::slice::from_ref(&resolved),
            &no_packed(),
            NumericPolicy::default(),
            EmitDevice::default(),
        )
        .expect("reuse succeeds");
        let fresh = emit_cuda(&resolved, &no_packed()).expect("emit succeeds");
        assert_eq!(reused, 0);
        assert_eq!(kernels, vec![fresh]);
    }

    fn matmul_reduce_op(rows: u32, cols: u32, reduce_op: ScalarOp) -> BoundOp {
        let mut program = Vec::new();
        let lhs = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(rows), Extent::Static(cols)],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: reduce_op,
                init: ReduceInit::Zero,
                operand: lhs,
                in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
                out_map: IndexMap::Affine(map::projection(2, &[0])),
                keep: Keep::Reduce,
                name: Some("row_reduce".into()),
            }),
        );
        let shapes = infer(&program, &[]).expect("infer succeeds");
        let bound = bind(
            &program,
            &shapes,
            &[NodeId((program.len() - 1) as u32)],
            proxima_numeric::NumericPolicy::default(),
        )
        .expect("bind succeeds");
        bound.into_iter().next().expect("one bound op")
    }

    /// `weight[rows, k] * activation[k]` summed over `k`, with the weight
    /// operand first or second. Returns the bound op and the weight's node.
    fn q4_0_matvec_op(rows: u32, k: u32, weight_first: bool) -> (BoundOp, NodeId) {
        let mut program = Vec::new();
        let weight = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(rows), Extent::Static(k)],
                name: None,
            },
        );
        let activation = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(k)],
                name: None,
            },
        );
        let weight_map = IndexMap::Affine(map::projection(2, &[0, 1]));
        let activation_map = IndexMap::Affine(map::projection(2, &[1]));
        let operands = if weight_first {
            vec![(weight, weight_map), (activation, activation_map)]
        } else {
            vec![(activation, activation_map), (weight, weight_map)]
        };
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands,
                name: None,
            },
        );
        append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: product,
                in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
                out_map: IndexMap::Affine(map::projection(2, &[0])),
                keep: Keep::Reduce,
                name: Some("q4_0_matvec".into()),
            }),
        );
        let shapes = infer(&program, &[]).expect("infer succeeds");
        let bound = bind(
            &program,
            &shapes,
            &[NodeId((program.len() - 1) as u32)],
            NumericPolicy::default(),
        )
        .expect("bind succeeds")
        .into_iter()
        .next()
        .expect("one bound op");
        (bound, weight)
    }

    fn q4_0_packed(weight: NodeId) -> PackedOperands {
        let mut packed = PackedOperands::new();
        packed.insert(weight, Codec::Q4_0);
        packed
    }

    #[test]
    fn q4_0_matvec_recogniser_matches_both_operand_orders() {
        let (cf0, cf0_weight) = q4_0_matvec_op(8, 64, false);
        let (c0f, c0f_weight) = q4_0_matvec_op(8, 64, true);

        for (bound, weight) in [(&cf0, cf0_weight), (&c0f, c0f_weight)] {
            let codecs = operand_codecs(bound, &q4_0_packed(weight));
            let (weight_slot, activation_slot) =
                q4_0_matvec(bound, &codecs).expect("a Q4_0 matvec is recognised in either order");
            assert_eq!(
                codecs[weight_slot],
                Some(Codec::Q4_0),
                "the recognised weight slot is the Q4_0-packed operand"
            );
            assert_eq!(
                codecs[activation_slot], None,
                "the recognised activation slot is the unpacked operand"
            );
        }
    }

    #[test]
    fn q4_0_matvec_recogniser_rejects_q6k_two_q4_0_and_gathered_and_non_add() {
        let (bound, weight) = q4_0_matvec_op(8, 64, true);
        let q4_0_weight_f32_activation = operand_codecs(&bound, &q4_0_packed(weight));

        let q6k_weight = [Some(Codec::Q6K), None];
        assert_eq!(
            q4_0_matvec(&bound, &q6k_weight),
            None,
            "Q6_K weight rejected"
        );

        let two_q4_0 = [Some(Codec::Q4_0), Some(Codec::Q4_0)];
        assert_eq!(
            q4_0_matvec(&bound, &two_q4_0),
            None,
            "two Q4_0 operands rejected"
        );

        let mut maximum = bound.clone();
        if let BoundOpKind::Reduce { reduce_op, .. } = &mut maximum.kind {
            *reduce_op = ScalarOp::Maximum;
        }
        assert_eq!(
            q4_0_matvec(&maximum, &q4_0_weight_f32_activation),
            None,
            "non-Add reduce rejected"
        );

        let mut gathered = bound.clone();
        if let BoundOpKind::Reduce { operands, .. } = &mut gathered.kind {
            let (_, activation_layout, _) = operands[1].clone();
            operands[1].2 = Some(Lookup {
                indices: weight,
                index_layout: activation_layout,
                element_stride: 1,
                extent: 1,
            });
        }
        assert_eq!(
            q4_0_matvec(&gathered, &q4_0_weight_f32_activation),
            None,
            "gathered operand rejected"
        );
    }

    #[test]
    fn q4_0_matvec_recogniser_rejects_an_activation_that_varies_across_rows() {
        let (bound, weight) = q4_0_matvec_op(8, 64, true);
        let codecs = operand_codecs(&bound, &q4_0_packed(weight));
        assert_eq!(
            q4_0_matvec(&bound, &codecs),
            Some((0, 1)),
            "control: the broadcast activation matches before the stride is touched"
        );

        let mut row_strided = bound.clone();
        if let BoundOpKind::Reduce { operands, .. } = &mut row_strided.kind {
            operands[1].1.strides[0] = 1;
        }
        assert_eq!(
            q4_0_matvec(&row_strided, &codecs),
            None,
            "an activation with a non-zero row stride is not broadcast and is rejected"
        );
    }

    fn activation_vector(k: usize) -> Vec<f32> {
        let mut lcg = Lcg(0x5eed_1536);
        (0..k).map(|_| lcg.next_unit()).collect()
    }

    #[test]
    fn q8_1_quantize_emits_one_warp_block_per_32_elements() {
        let activation = activation_vector(1536);
        let kernel = emit_q8_1_quantize(NodeId(0), NodeId(1), activation.len() as u64)
            .expect("1536 is a whole number of q8_1 blocks");

        assert_eq!(kernel.grid.threads(), 48 * WARP_SIZE);
        assert_eq!(kernel.grid.block_width(), Some(WARP_SIZE));
        assert_eq!(
            kernel.bindings,
            vec![
                Binding::Input(NodeId(0)),
                Binding::Output(NodeId(1)),
                Binding::Uniforms,
            ]
        );
        assert_eq!(kernel.entry, "omega_cuda_q8_1_quantize");
        assert!(
            kernel
                .source
                .contains("#define PROXIMA_ALL_LANES 0xffffffffu")
        );
        assert!(kernel.source.contains("__shfl_xor_sync(PROXIMA_ALL_LANES,"));
        assert!(
            kernel
                .source
                .find("#define PROXIMA_ALL_LANES")
                .expect("define")
                < kernel.source.find("PROXIMA_ALL_LANES,").expect("use"),
            "the hand-built source must bind the token before it uses it"
        );
        assert!(kernel.source.contains("cuda_fp16.h"));
        assert!(kernel.prologue.is_empty());
    }

    fn q8_1_quantize_op() -> BoundOp {
        let layout = BlockLayout::Q8_1;
        let width = 512_usize;
        let bytes = (width / usize::from(layout.elements) * usize::from(layout.block_bytes)) as u64;
        BoundOp {
            node: NodeId(1),
            dtype: DType::UINT8,
            extents: vec![3, bytes],
            kind: BoundOpKind::BlockQuantize {
                operands: vec![(
                    NodeId(0),
                    Layout {
                        base: 0,
                        strides: vec![width as i64, 1].into(),
                    },
                    None,
                )],
                layout: Box::new(layout),
                arithmetic: ScaleArithmetic::Quotient,
            },
        }
    }

    #[test]
    fn a_block_quantize_kernel_returns_only_after_its_full_mask_shuffles_on_every_target() {
        let bound = q8_1_quantize_op();
        let cuda = emit_cuda_with_policy(&bound, &no_packed(), NumericPolicy::default())
            .expect("cuda emits");
        let hip32 = emit_hip_at_wave(
            HipWave::Wave32,
            &bound,
            &no_packed(),
            NumericPolicy::default(),
            EmitDevice::default(),
            &OperandDtypes::new(),
        )
        .expect("a 32-lane hip target renders block quantize under the one lowering");
        let hip64 = emit_hip_at_wave(
            HipWave::Wave64,
            &bound,
            &no_packed(),
            NumericPolicy::default(),
            EmitDevice::default(),
            &OperandDtypes::new(),
        )
        .expect("a 64-lane hip target renders block quantize under the one lowering");

        for (target, kernel) in [("cuda", cuda), ("hip32", hip32), ("hip64", hip64)] {
            let first_return = kernel
                .source
                .find("return")
                .expect("the dead-lane exit exists");
            let last_shuffle = kernel
                .source
                .rfind("__shfl_xor_sync")
                .expect("the shuffles exist");
            assert!(
                first_return > last_shuffle,
                "{target}: a lane returns before the full-mask shuffles finish"
            );
            assert!(
                kernel.source.contains("live ? group : u.groups - 1"),
                "{target}: dead lanes still run the shuffles"
            );
        }
    }

    #[test]
    fn a_block_quantize_kernel_binds_the_lane_mask_it_uses() {
        let bound = q8_1_quantize_op();

        let kernel = emit_cuda_with_policy(&bound, &no_packed(), NumericPolicy::default())
            .expect("a q8_1 run layout emits a quantize kernel");

        assert!(
            kernel
                .source
                .contains("#define PROXIMA_ALL_LANES 0xffffffffu")
        );
        assert!(kernel.source.contains("__shfl_xor_sync(PROXIMA_ALL_LANES,"));
        assert!(
            kernel
                .source
                .find("#define PROXIMA_ALL_LANES")
                .expect("define")
                < kernel.source.find("PROXIMA_ALL_LANES,").expect("use"),
            "the block-quantize source must bind the token before it uses it"
        );
    }

    #[test]
    fn q8_1_quantize_rejects_a_length_that_is_not_a_block_multiple() {
        for length in [0_u64, 1537] {
            let error = emit_q8_1_quantize(NodeId(0), NodeId(1), length)
                .expect_err("a length that is not a 32-element block multiple is rejected");
            assert!(matches!(
                error,
                EmitError::CudaUnsupportedOpKind {
                    node: NodeId(0),
                    ..
                }
            ));
        }
        assert!(emit_q8_1_quantize(NodeId(0), NodeId(1), 1536).is_ok());
    }

    #[test]
    fn emit_cuda_with_policy_leaves_prologue_empty_for_the_q4_0_matvec_flag_on_and_off() {
        let (bound, weight) = q4_0_matvec_op(8, 64, true);
        let packed = q4_0_packed(weight);
        let flag_off = emit_cuda_with_policy(&bound, &packed, NumericPolicy::default())
            .expect("q4_0 matvec emits with the flag off");
        let flag_on = emit_cuda_with_policy(
            &bound,
            &packed,
            NumericPolicy::default().with_activation_quantization(true),
        )
        .expect("q4_0 matvec emits with the flag on");

        assert!(flag_off.prologue.is_empty());
        assert!(flag_on.prologue.is_empty());
        assert!(!flag_off.source.contains("blockdot_"));
        assert!(
            flag_on.source.contains("blockdot_"),
            "the flag-on q4_0 matvec reads the layout-driven int8 dot"
        );
        assert_ne!(flag_on.entry, flag_off.entry);
    }

    #[test]
    fn entry_name_is_unchanged_with_the_flag_off_and_differs_with_it_on() {
        let (bound, weight) = q4_0_matvec_op(8, 64, true);
        let packed = q4_0_packed(weight);
        let quantized = operand_codecs(&bound, &packed);
        let flag_off = entry_name(
            Target::CUDA,
            &bound,
            &packed,
            &quantized,
            NumericPolicy::default(),
            EmitDevice::default(),
        );
        let flag_on = entry_name(
            Target::CUDA,
            &bound,
            &packed,
            &quantized,
            NumericPolicy::default().with_activation_quantization(true),
            EmitDevice::default(),
        );

        assert_eq!(
            flag_off,
            format!(
                "{}_gid64c8",
                crate::identity::kernel_identity(
                    crate::identity::KernelLanguage::Cuda,
                    &bound,
                    &packed,
                    crate::identity::MetalOnlyExtras::default(),
                    NumericPolicy::default(),
                )
            ),
            "with the flag off the entry name is the pre-existing identity"
        );
        assert_ne!(
            flag_off, flag_on,
            "the dp4a body must not share the f32 entry name"
        );
    }

    #[test]
    fn associative_reduce_emits_warp_shuffle_cooperative_kernel() {
        let bound = matmul_reduce_op(4, 4096, ScalarOp::Add);
        let kernel = emit_cuda_with_policy(&bound, &no_packed(), NumericPolicy::llama_relaxed())
            .expect("emit succeeds");
        assert!(kernel.source.contains("__shfl_down_sync"));
        assert_eq!(kernel.grid.block_width(), Some(WARP_SIZE));
        assert_eq!(kernel.grid.threads(), 4 * WARP_SIZE);
    }

    #[test]
    fn non_associative_reduce_stays_serial() {
        let bound = matmul_reduce_op(4, 8, ScalarOp::Subtract);
        let kernel = emit_cuda(&bound, &no_packed()).expect("emit succeeds");
        assert!(!kernel.source.contains("__shfl_down_sync"));
        assert!(kernel.grid.block_width().is_none());
    }

    fn scan_op(extent: u32) -> BoundOp {
        let mut program = Vec::new();
        let source = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(extent)],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: source,
                in_map: IndexMap::Affine(map::projection(1, &[0])),
                out_map: IndexMap::Affine(map::projection(1, &[0])),
                keep: Keep::Scan,
                name: Some("prefix_sum".into()),
            }),
        );
        let shapes = infer(&program, &[]).expect("infer succeeds");
        let bound = bind(
            &program,
            &shapes,
            &[NodeId((program.len() - 1) as u32)],
            proxima_numeric::NumericPolicy::default(),
        )
        .expect("bind succeeds");
        bound.into_iter().next().expect("one bound op")
    }

    #[test]
    fn scan_emits_single_thread_serial_kernel() {
        let bound = scan_op(16);
        let kernel = emit_cuda(&bound, &no_packed()).expect("emit succeeds");
        assert!(kernel.source.contains("if (gid != 0) { return; }"));
        assert_eq!(kernel.grid.threads(), 1);
    }

    /// `table[ids[s], d]` over iteration space `(s, d)` — the same worked
    /// example `crate::msl`'s own `embedding_lookup_op` test helper uses.
    fn embedding_lookup_op(vocab: u32, dim: u32, seq: u32) -> BoundOp {
        let mut program = Vec::new();
        let table = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(vocab), Extent::Static(dim)],
                name: None,
            },
        );
        let ids = append(
            &mut program,
            Op::Input {
                dtype: DType::INT32,
                shape: vec![Extent::Static(seq)],
                name: None,
            },
        );
        let gathered_map = IndexMap::Computed {
            indices: ids,
            index_map: map::projection(2, &[0]),
            base: map::IndexPattern {
                iter_rank: 2,
                axes: vec![
                    map::AxisIndex::default(),
                    map::AxisIndex {
                        terms: vec![AxisTerm::projection(1)].into(),
                        offset: 0,
                        len: None,
                    },
                ],
            },
            gathered_dim: 0,
        };
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: vec![(table, gathered_map)],
                name: None,
            },
        );
        let shapes = infer(&program, &[]).expect("embedding lookup infers");
        bind(
            &program,
            &shapes,
            &[NodeId((program.len() - 1) as u32)],
            proxima_numeric::NumericPolicy::default(),
        )
        .expect("embedding lookup lowers")
        .into_iter()
        .next()
        .expect("one bound emitted")
    }

    #[test]
    fn gather_emits_fault_buffer_and_atomic_exchange_check() {
        let bound = embedding_lookup_op(50_000, 8, 4);
        let kernel = emit_cuda(&bound, &no_packed()).expect("emit succeeds");
        assert!(
            kernel
                .source
                .contains("atomicExch(&fault[0], (unsigned int)fetched0);")
        );
        assert_eq!(
            kernel.bindings,
            vec![
                Binding::Input(bound.operands()[0].0),
                Binding::Indices(
                    bound.operands()[0]
                        .2
                        .as_ref()
                        .expect("operand 0 gathers")
                        .indices
                ),
                Binding::Output(bound.node),
                Binding::Uniforms,
                Binding::Fault,
            ]
        );
    }

    #[test]
    fn q2k_and_q3k_emit_distinct_cuda_unpack_paths() {
        let (q2_bound, q2_packed) =
            packed_elementwise_op(Codec::Q2K, Q2K_BLOCK_BYTES, Q2K_BLOCK_ELEMENTS);
        let (q3_bound, q3_packed) =
            packed_elementwise_op(Codec::Q3K, Q3K_BLOCK_BYTES, Q3K_BLOCK_ELEMENTS);
        let q2 = emit_cuda(&q2_bound, &q2_packed).expect("q2k emits");
        let q3 = emit_cuda(&q3_bound, &q3_packed).expect("q3k emits");
        assert!(q2.source.contains("q2k_element"));
        assert!(q3.source.contains("q3k_element"));
        assert_ne!(q2.entry, q3.entry);
    }

    fn packed_elementwise_op(
        codec: Codec,
        block_bytes: usize,
        block_elements: usize,
    ) -> (BoundOp, PackedOperands) {
        let mut program = Vec::new();
        let weight = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(block_elements as u32)],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: vec![(weight, IndexMap::Affine(map::projection(1, &[0])))],
                name: None,
            },
        );
        let shapes = infer(&program, &[]).expect("infer succeeds");
        let bound = bind(
            &program,
            &shapes,
            &[NodeId((program.len() - 1) as u32)],
            proxima_numeric::NumericPolicy::default(),
        )
        .expect("bind succeeds");
        let bound = bound.into_iter().next().expect("one bound op");
        let mut packed = BTreeMap::new();
        packed.insert(bound.operands()[0].0, codec);
        let _ = block_bytes;
        (bound, packed)
    }

    #[test]
    fn q4k_operand_emits_q4k_element_read() {
        let (bound, packed) =
            packed_elementwise_op(Codec::Q4K, Q4K_BLOCK_BYTES, Q4K_BLOCK_ELEMENTS);
        let kernel = emit_cuda(&bound, &packed).expect("emit succeeds");
        assert!(kernel.source.contains("q4k_element(in0"));
        assert!(kernel.source.contains(&format!("* {Q4K_BLOCK_BYTES}")));
    }

    /// `Σ_k table[ids[s], k]` over iteration space `(s, k)`. With
    /// `index_depends_on_reduction` the index also varies with `k`, so its
    /// stride on the reduction dim is nonzero and the reduce must stay serial.
    fn gathered_reduce_op(
        vocab: u32,
        width: u32,
        seq: u32,
        index_depends_on_reduction: bool,
    ) -> BoundOp {
        let mut program = Vec::new();
        let table = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(vocab), Extent::Static(width)],
                name: None,
            },
        );
        let (index_shape, index_map) = if index_depends_on_reduction {
            (
                vec![Extent::Static(seq), Extent::Static(width)],
                map::projection(2, &[0, 1]),
            )
        } else {
            (vec![Extent::Static(seq)], map::projection(2, &[0]))
        };
        let ids = append(
            &mut program,
            Op::Input {
                dtype: DType::INT32,
                shape: index_shape,
                name: None,
            },
        );
        let gathered_map = IndexMap::Computed {
            indices: ids,
            index_map,
            base: map::IndexPattern {
                iter_rank: 2,
                axes: vec![
                    map::AxisIndex::default(),
                    map::AxisIndex {
                        terms: vec![AxisTerm::projection(1)].into(),
                        offset: 0,
                        len: None,
                    },
                ],
            },
            gathered_dim: 0,
        };
        let activation = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(seq), Extent::Static(width)],
                name: None,
            },
        );
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: vec![
                    (table, gathered_map),
                    (activation, IndexMap::Affine(map::projection(2, &[0, 1]))),
                ],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: product,
                in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
                out_map: IndexMap::Affine(map::projection(2, &[0])),
                keep: Keep::Reduce,
                name: Some("gathered_row_reduce".into()),
            }),
        );
        let shapes = infer(&program, &[]).expect("gathered reduce infers");
        bind(
            &program,
            &shapes,
            &[NodeId((program.len() - 1) as u32)],
            proxima_numeric::NumericPolicy::default(),
        )
        .expect("gathered reduce lowers")
        .into_iter()
        .next()
        .expect("one bound emitted")
    }

    /// `Σ_k experts[ids[s], r, k] * activation[k]` over `(s, r, k)`: a stacked MoE product
    /// whose one activation row is shared by every routed expert.
    fn stacked_expert_op(experts: u32, rows: u32, width: u32, slots: u32) -> BoundOp {
        stacked_expert_op_with_activation(experts, rows, width, slots, false)
    }

    fn index_dtype() -> DType {
        DType::INT32
    }

    /// With `per_slot` the activation is `[slots, width]`, as a stacked down product reads one
    /// SwiGLU row per routed expert.
    fn stacked_expert_op_with_activation(
        experts: u32,
        rows: u32,
        width: u32,
        slots: u32,
        per_slot: bool,
    ) -> BoundOp {
        let mut program = Vec::new();
        let weight = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![
                    Extent::Static(experts),
                    Extent::Static(rows),
                    Extent::Static(width),
                ],
                name: None,
            },
        );
        let ids = append(
            &mut program,
            Op::Input {
                dtype: index_dtype(),
                shape: vec![Extent::Static(slots)],
                name: None,
            },
        );
        let activation = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: if per_slot {
                    vec![Extent::Static(slots), Extent::Static(width)]
                } else {
                    vec![Extent::Static(width)]
                },
                name: None,
            },
        );
        let activation_axes: &[u16] = if per_slot { &[0, 2] } else { &[2] };
        let axis = |dim: u16| map::AxisIndex {
            terms: vec![AxisTerm::projection(dim)].into(),
            offset: 0,
            len: None,
        };
        let gathered_map = IndexMap::Computed {
            indices: ids,
            index_map: map::projection(3, &[0]),
            base: map::IndexPattern {
                iter_rank: 3,
                axes: vec![map::AxisIndex::default(), axis(1), axis(2)],
            },
            gathered_dim: 0,
        };
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: vec![
                    (weight, gathered_map),
                    (
                        activation,
                        IndexMap::Affine(map::projection(3, activation_axes)),
                    ),
                ],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: product,
                in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
                out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
                keep: Keep::Reduce,
                name: Some("stacked_expert_product".into()),
            }),
        );
        let shapes = infer(&program, &[]).expect("stacked expert reduce infers");
        bind(
            &program,
            &shapes,
            &[NodeId((program.len() - 1) as u32)],
            proxima_numeric::NumericPolicy::default(),
        )
        .expect("stacked expert reduce lowers")
        .into_iter()
        .next()
        .expect("one bound emitted")
    }

    #[test]
    fn a_stacked_q8_0_expert_product_takes_the_staged_dp4a_with_the_gather_base_in_the_row_address()
    {
        let bound = stacked_expert_op(32, 512, 1024, 8);
        let mut packed = BTreeMap::new();
        packed.insert(bound.operands()[0].0, Codec::Q8_0);
        let kernel = emit_cuda_with_policy(
            &bound,
            &packed,
            NumericPolicy::default().with_activation_quantization(true),
        )
        .expect("emit succeeds");
        let source = &kernel.source;
        let fetch = source
            .find("long long fetched0 =")
            .expect("per-row expert fetch");
        let row = source
            .find("const long long row_element = u.operand_base[0] + packed_row * 1024 + gather_base0;")
            .expect("row address carries the gather base");
        assert!(fetch < row, "the expert fetch precedes the row address");
        assert!(source.contains("__dp4a"), "the dot is the staged dp4a body");
        assert!(
            source.contains("atomicExch(&fault[0]"),
            "an out-of-range expert records a fault"
        );
        assert!(kernel.entry.contains("_smv"), "{}", kernel.entry);
        assert!(kernel.entry.contains("_sg1"), "{}", kernel.entry);
        assert!(source.contains(&kernel.entry));
    }

    fn dense_expert_free_op(rows: u32, width: u32, tokens: u32) -> BoundOp {
        let dtype = proxima_numeric::Numerics::default()
            .activation
            .to_dtype()
            .expect("activation format has a dtype");
        let mut program = Vec::new();
        let weight = append(
            &mut program,
            Op::Input {
                dtype,
                shape: vec![Extent::Static(rows), Extent::Static(width)],
                name: None,
            },
        );
        let activation = append(
            &mut program,
            Op::Input {
                dtype,
                shape: vec![Extent::Static(tokens), Extent::Static(width)],
                name: None,
            },
        );
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype,
                body: ScalarOp::Multiply,
                operands: vec![
                    (weight, IndexMap::Affine(map::projection(3, &[0, 2]))),
                    (activation, IndexMap::Affine(map::projection(3, &[1, 2]))),
                ],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Reduce(Reduce {
                dtype,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: product,
                in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
                out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
                keep: Keep::Reduce,
                name: Some("dense_product".into()),
            }),
        );
        let shapes = infer(&program, &[]).expect("dense reduce infers");
        bind(
            &program,
            &shapes,
            &[NodeId((program.len() - 1) as u32)],
            proxima_numeric::NumericPolicy::default(),
        )
        .expect("dense reduce lowers")
        .into_iter()
        .next()
        .expect("one bound emitted")
    }

    fn packed_expert_weight(bound: &BoundOp, codec: Codec) -> PackedOperands {
        let mut packed = PackedOperands::new();
        packed.insert(bound.operands()[0].0, codec);
        packed
    }

    fn grouped_codecs() -> impl Iterator<Item = Codec> {
        Codec::ALL.into_iter().filter(|codec| is_mma_weight(*codec))
    }

    fn grouped_pair(bound: &BoundOp, codec: Codec) -> Option<([CudaKernel; 2], usize)> {
        let packed = packed_expert_weight(bound, codec);
        emit_cuda_grouped_on_device(
            bound,
            &packed,
            NumericPolicy::llama_relaxed().with_input_rounding(true),
            EmitDevice::default(),
        )
        .expect("grouped emit succeeds")
    }

    #[test]
    fn a_gathered_expert_product_above_the_grouped_minimum_renders_a_prepass_and_a_grouped_kernel_for_every_decoded_codec()
     {
        let slots = u32::try_from(crate::sized::CUDA_GROUPED_CONTRACTION_MIN_TOKENS)
            .expect("minimum fits")
            + 8;
        let bound = stacked_expert_op(8, 128, 512, slots);
        assert!(
            grouped_codecs().count() > 0,
            "the decode table accepts codecs"
        );
        for codec in grouped_codecs() {
            let (kernels, words) = grouped_pair(&bound, codec)
                .unwrap_or_else(|| panic!("the grouped form is taken for {codec:?}"));
            let [prepass, grouped] = kernels;
            assert!(
                prepass.entry.ends_with("_route_prepass"),
                "{}",
                prepass.entry
            );
            assert!(
                prepass.entry.starts_with(&grouped.entry),
                "the prepass shares the grouped kernel's name"
            );
            assert!(grouped.entry.contains("_grp1"), "{}", grouped.entry);
            assert_eq!(
                prepass.source, grouped.source,
                "both entries live in one module"
            );
            assert!(
                grouped.source.contains("scratch0"),
                "the grouped kernel runs the shared tile loop"
            );
            assert!(
                grouped.source.contains("const unsigned int *tile_list"),
                "activation rows come through the compacted list"
            );
            assert!(
                grouped.source.contains("tile_expert_base + tile_index"),
                "the slice names its expert from the tile table"
            );
            assert!(
                grouped
                    .source
                    .contains("grouped_expert * u.gather_element_stride[0]"),
                "the weight is read at the slice's expert"
            );
            assert!(
                prepass.source.contains("__ballot_sync"),
                "the prepass ranks rows by ballot"
            );
            assert!(words > 0);
        }
    }

    fn int8_grouped_codecs() -> impl Iterator<Item = Codec> {
        grouped_codecs().filter(|codec| is_int8_weight(Target::CUDA, *codec))
    }

    fn int8_grouped_pair(bound: &BoundOp, codec: Codec) -> Option<([CudaKernel; 2], usize)> {
        let mut packed = packed_expert_weight(bound, codec);
        let activation = Codec::ALL
            .into_iter()
            .find(|codec| codec.is_quantized_activation())
            .expect("a quantized activation codec");
        packed.insert(bound.operands()[1].0, activation);
        let policy = NumericPolicy::llama_relaxed().with_activation_quantization(true);
        emit_cuda_grouped_on_device(bound, &packed, policy, EmitDevice::default())
            .expect("grouped emit succeeds")
    }

    #[test]
    fn a_gathered_expert_product_over_a_prequantized_activation_renders_the_grouped_kernel_on_the_int8_tile()
     {
        let slots = u32::try_from(crate::sized::CUDA_GROUPED_CONTRACTION_MIN_TOKENS)
            .expect("minimum fits")
            + 8;
        let bound = stacked_expert_op(8, 128, 512, slots);
        assert!(
            int8_grouped_codecs().count() > 0,
            "the int8 table accepts codecs"
        );
        for codec in int8_grouped_codecs() {
            let (kernels, words) = int8_grouped_pair(&bound, codec)
                .unwrap_or_else(|| panic!("the grouped form is taken for {codec:?}"));
            let [prepass, grouped] = kernels;
            assert!(
                prepass.entry.ends_with("_route_prepass"),
                "{}",
                prepass.entry
            );
            assert!(grouped.entry.contains("_grp1"), "{}", grouped.entry);
            assert!(
                grouped.source.contains("mma_s8("),
                "{codec:?}: the int8 mma is the tile"
            );
            assert!(
                grouped.source.contains("act_tile"),
                "{codec:?}: the activation stages as int8 codes"
            );
            assert!(
                !grouped.source.contains("act_high"),
                "{codec:?}: no wide activation tile"
            );
            assert!(
                grouped.source.contains("tile_list[token]"),
                "{codec:?}: activation rows come through the compacted list"
            );
            assert!(
                grouped
                    .source
                    .contains("grouped_expert * u.gather_element_stride[0]"),
                "{codec:?}: the weight is read at the slice's expert"
            );
            assert!(
                prepass.source.contains("__ballot_sync"),
                "{codec:?}: the prepass ranks rows by ballot"
            );
            assert!(words > 0);
        }
    }

    #[test]
    fn the_plain_emit_of_a_grouped_product_is_the_grouped_kernel_with_its_prepass_as_the_prologue()
    {
        let slots = u32::try_from(crate::sized::CUDA_GROUPED_CONTRACTION_MIN_TOKENS)
            .expect("minimum fits")
            + 8;
        let bound = stacked_expert_op(8, 128, 512, slots);
        for codec in grouped_codecs() {
            let packed = packed_expert_weight(&bound, codec);
            let kernel = emit_cuda_with_policy(&bound, &packed, NumericPolicy::llama_relaxed().with_input_rounding(true))
                .expect("emit succeeds");
            let (pair, words) = grouped_pair(&bound, codec).expect("the grouped form is taken");
            assert_eq!(kernel.entry, pair[1].entry);
            assert_eq!(kernel.route_compaction_words, words);
            assert_eq!(kernel.prologue.len(), 1, "{codec:?}");
            assert_eq!(kernel.prologue[0].entry, pair[0].entry);
            assert!(
                !kernel.prologue[0]
                    .bindings
                    .iter()
                    .any(|binding| matches!(binding, Binding::Output(_)))
            );
        }
    }

    #[test]
    fn the_dense_product_keeps_the_tiled_mma_kernel_and_takes_no_grouped_form() {
        let bound = dense_expert_free_op(128, 512, 200);
        for codec in grouped_codecs() {
            let packed = packed_expert_weight(&bound, codec);
            let kernel = emit_cuda_with_policy(&bound, &packed, NumericPolicy::llama_relaxed())
                .expect("dense emit succeeds");
            assert!(kernel.entry.contains("_mma"), "{}", kernel.entry);
            assert!(!kernel.entry.contains("_grp1"), "{}", kernel.entry);
            assert!(grouped_pair(&bound, codec).is_none());
        }
    }

    #[test]
    fn a_stored_mma_operand_weight_gemm_rounds_the_activation_once_under_either_rounding_permission()
     {
        let bound = dense_expert_free_op(128, 512, 200);
        let codec = Target::CUDA
            .mma_operand_codec()
            .expect("the cuda target names its mma operand");
        let quantized = operand_codecs(&bound, &packed_expert_weight(&bound, codec));
        let single = |policy: NumericPolicy| {
            mma_gemm_plan(&bound, &quantized, policy)
                .expect("several-token gemm takes the mma plan")
                .single_activation
        };

        assert!(single(
            NumericPolicy::llama_relaxed().with_input_rounding(true)
        ));
        assert!(single(
            NumericPolicy::llama_relaxed().with_activation_quantization(true)
        ));
        assert!(!single(NumericPolicy::llama_relaxed()));
    }

    #[test]
    fn a_stored_mma_operand_weight_gemm_accumulates_straight_into_the_output_fragments() {
        let bound = dense_expert_free_op(128, 512, 200);
        let codec = Target::CUDA
            .mma_operand_codec()
            .expect("the cuda target names its mma operand");
        let packed = packed_expert_weight(&bound, codec);
        let kernel = emit_cuda_with_policy(&bound, &packed, NumericPolicy::llama_relaxed())
            .expect("emit succeeds");

        assert!(kernel.entry.contains("_mma"), "{}", kernel.entry);
        assert!(
            !kernel.source.contains("scratch0"),
            "a unit-scale weight needs no scratch fragment"
        );
        assert!(
            !kernel.source.contains("weight_scale"),
            "a unit-scale weight stages no scale"
        );
        assert!(
            kernel.source.contains("mma_m16n8k8(acc0"),
            "the mma accumulates into acc"
        );
    }

    #[test]
    fn a_stored_mma_operand_weight_gemm_prefetches_the_next_stage_into_a_register() {
        let bound = dense_expert_free_op(128, 512, 200);
        let codec = Target::CUDA
            .mma_operand_codec()
            .expect("the cuda target names its mma operand");
        let packed = packed_expert_weight(&bound, codec);
        let rounded = NumericPolicy::llama_relaxed().with_input_rounding(true);
        let kernel = emit_cuda_with_policy(&bound, &packed, rounded).expect("emit succeeds");
        let source = kernel.source.as_str();
        let load = "(__half2 *)&weight_next";
        let loop_start = source
            .find("for (long long stage_first")
            .expect("the stage loop is emitted");
        let guard = source
            .find("if (stage_first + 32 < u.reduction_total)")
            .expect("the prefetch guard is emitted");

        assert_eq!(source.matches(load).count(), 2, "{source}");
        assert!(
            source[..loop_start].contains(load),
            "stage zero loads before the loop"
        );
        assert!(
            source[guard..].contains(load),
            "the next stage loads inside the prefetch guard"
        );
        assert!(
            source.contains("weight_q[load_row][load_segment] = weight_next;"),
            "the stage stores the register"
        );
        assert!(
            !source.contains("weight_pairs"),
            "the direct path decodes no in-stage weight"
        );

        let split = emit_cuda_with_policy(&bound, &packed, NumericPolicy::llama_relaxed())
            .expect("emit succeeds");
        assert!(
            !split.source.contains("weight_next"),
            "the split high/low activation path loads the weight in-stage"
        );
    }

    #[test]
    fn a_packed_weight_gemm_keeps_the_scratch_fragment_and_the_scale_fold() {
        let bound = dense_expert_free_op(128, 512, 200);
        let operand = Target::CUDA.mma_operand_codec();
        let codec = grouped_codecs()
            .find(|codec| Some(*codec) != operand && codec.scale().is_some())
            .expect("a packed mma codec");
        let packed = packed_expert_weight(&bound, codec);
        let kernel = emit_cuda_with_policy(&bound, &packed, NumericPolicy::llama_relaxed())
            .expect("emit succeeds");

        assert!(
            kernel.source.contains("scratch0"),
            "{codec:?}: the scratch fragment stays"
        );
        assert!(
            kernel.source.contains("mma_m16n8k8(scratch0"),
            "{codec:?}: the mma accumulates into scratch"
        );
        assert!(
            kernel.source.contains("weight_scale"),
            "{codec:?}: the scale is staged"
        );
    }

    #[test]
    fn an_activation_by_constant_product_takes_the_tiled_entry_with_no_packed_operand() {
        for (rows, width, tokens) in [(128, 512, 200), (201, 400, 3000)] {
            let bound = dense_expert_free_op(rows, width, tokens);
            let kernel = emit_cuda_with_policy(
                &bound,
                &PackedOperands::new(),
                NumericPolicy::llama_relaxed(),
            )
            .expect("emit succeeds");
            let case = format!("{rows} features, reduction {width}, {tokens} tokens");
            assert!(kernel.entry.contains("_mma"), "{case}: {}", kernel.entry);
            assert!(
                kernel.source.contains("w_low_a"),
                "{case}: the stored weight stages its low part"
            );
            assert!(
                kernel
                    .source
                    .contains("stage_first + load_segment < u.reduction_total"),
                "{case}: the tail stage is masked"
            );
            assert_eq!(
                kernel.grid.block_width(),
                Some(GEMM_THREADS),
                "{case}: one tile block per launch"
            );
        }
    }

    #[test]
    fn a_reduce_kernel_names_the_path_its_emitter_took() {
        let bound = dense_expert_free_op(128, 512, 200);
        let tiled = emit_cuda_with_policy(
            &bound,
            &PackedOperands::new(),
            NumericPolicy::llama_relaxed(),
        )
        .expect("tiled emit succeeds");
        let exact =
            emit_cuda_with_policy(&bound, &PackedOperands::new(), NumericPolicy::bit_exact())
                .expect("exact emit succeeds");
        let row_sum = emit_cuda_with_policy(
            &matmul_reduce_op(4, 8, ScalarOp::Add),
            &PackedOperands::new(),
            NumericPolicy::llama_relaxed(),
        )
        .expect("row reduce emits");

        assert_eq!(tiled.reduce_path, "mma-gemm", "{}", tiled.entry);
        assert!(
            !exact.reduce_path.starts_with("mma-gemm"),
            "{}",
            exact.reduce_path
        );
        assert!(
            !row_sum.reduce_path.starts_with("mma-gemm"),
            "{}",
            row_sum.reduce_path
        );
        for kernel in [&exact, &row_sum] {
            assert!(
                [
                    "staged-matvec",
                    "row-tile-cooperative",
                    "cooperative-reduce",
                    "serial-reduce"
                ]
                .contains(&kernel.reduce_path),
                "{}",
                kernel.reduce_path
            );
        }
        assert_ne!(tiled.reduce_path, row_sum.reduce_path);
    }

    #[test]
    fn an_activation_by_constant_product_under_the_exact_policy_keeps_the_generic_reduce() {
        let bound = dense_expert_free_op(128, 512, 200);
        let kernel =
            emit_cuda_with_policy(&bound, &PackedOperands::new(), NumericPolicy::bit_exact())
                .expect("emit succeeds");

        assert!(!kernel.entry.contains("_mma"), "{}", kernel.entry);
        assert!(
            !kernel.source.contains("mma"),
            "the exact policy never rounds an operand into a tensor-core tile"
        );
    }

    #[test]
    fn a_gathered_product_below_the_grouped_minimum_keeps_the_cooperative_reduce() {
        let bound = stacked_expert_op(8, 128, 512, 8);
        for codec in grouped_codecs() {
            assert!(grouped_pair(&bound, codec).is_none());
            let packed = packed_expert_weight(&bound, codec);
            let kernel = emit_cuda_with_policy(&bound, &packed, NumericPolicy::llama_relaxed())
                .expect("emit succeeds");
            assert!(!kernel.entry.contains("_mma"), "{}", kernel.entry);
            assert!(!kernel.entry.contains("_grp1"), "{}", kernel.entry);
            assert!(kernel.prologue.is_empty());
        }
    }

    #[test]
    fn the_cuda_grant_names_the_grouped_form_now_the_driver_launches_it() {
        assert!(
            executes(&Target::CUDA)
                .forms
                .contains(Form::GroupedContraction)
        );
    }

    #[test]
    fn a_stacked_q8_0_expert_product_without_the_activation_grant_declines_the_staged_plan() {
        let bound = stacked_expert_op(32, 512, 1024, 8);
        let mut packed = BTreeMap::new();
        packed.insert(bound.operands()[0].0, Codec::Q8_0);
        let kernel = emit_cuda_with_policy(&bound, &packed, NumericPolicy::default())
            .expect("emit succeeds");
        assert!(!kernel.entry.contains("_smv"), "{}", kernel.entry);
        assert!(!kernel.entry.contains("_sg1"), "{}", kernel.entry);
        assert!(!kernel.source.contains("__dp4a"));
    }

    fn emit_stacked_down(per_slot: bool, activation: Option<Codec>) -> CudaKernel {
        let bound = stacked_expert_op_with_activation(32, 1024, 512, 8, per_slot);
        let mut packed = BTreeMap::new();
        packed.insert(bound.operands()[0].0, Codec::Q8_0);
        if let Some(codec) = activation {
            packed.insert(bound.operands()[1].0, codec);
        }
        emit_cuda_with_policy(
            &bound,
            &packed,
            NumericPolicy::default().with_activation_quantization(true),
        )
        .expect("emit succeeds")
    }

    #[test]
    fn a_stacked_q8_0_down_product_with_a_per_slot_activation_adds_the_slot_offset_and_a_distinct_name()
     {
        let kernel = emit_stacked_down(true, Some(Codec::Q8_1Grouped));
        let source = &kernel.source;
        assert!(kernel.entry.contains("_smv"), "{}", kernel.entry);
        assert!(kernel.entry.contains("_sg1"), "{}", kernel.entry);
        assert!(kernel.entry.contains("_ss1"), "{}", kernel.entry);
        assert!(source.contains("act_row_element += coord0 * u.operand_strides[1][0];"));
        assert!(source.contains("act_row_byte[row] = (act_row_element / 128) * 144LL;"));
        assert!(source.contains("staged_blocks + act_row_byte[row] + ((chunk) / 4) * 144"));
        let row_loop = source
            .find("if (row_start[row] == 0) { continue; }")
            .expect("row loop");
        let load = source
            .find("staged_blocks + act_row_byte[row]")
            .expect("per-row activation load");
        assert!(
            row_loop < load,
            "the activation is loaded per row, inside the row loop"
        );
    }

    #[test]
    fn a_stacked_down_product_whose_activation_is_not_pre_quantized_declines_the_staged_plan() {
        let kernel = emit_stacked_down(true, None);
        assert!(!kernel.entry.contains("_ss1"), "{}", kernel.entry);
        assert!(!kernel.entry.contains("_smv"), "{}", kernel.entry);
        assert!(!kernel.source.contains("act_row_byte"));
    }

    #[test]
    fn a_stacked_product_with_a_shared_pre_quantized_activation_keeps_the_shared_text_and_name() {
        let kernel = emit_stacked_down(false, Some(Codec::Q8_1Grouped));
        assert!(kernel.entry.contains("_smv"), "{}", kernel.entry);
        assert!(!kernel.entry.contains("_ss1"), "{}", kernel.entry);
        assert!(!kernel.source.contains("act_row_byte"));
        assert!(
            kernel
                .source
                .contains("staged_blocks + ((chunk) / 4) * 144")
        );
    }

    #[test]
    fn a_staged_matvec_without_a_gather_keeps_its_entry_name_and_row_address() {
        let (bound, weight) = q4_0_matvec_op(8, 64, true);
        let packed = q4_0_packed(weight);
        let kernel = emit_cuda_with_policy(
            &bound,
            &packed,
            NumericPolicy::default().with_activation_quantization(true),
        )
        .expect("emit succeeds");
        assert!(!kernel.entry.contains("_sg1"), "{}", kernel.entry);
        assert!(!kernel.source.contains("gather_base"));
    }

    #[test]
    fn reduction_invariant_gathered_reduce_is_cooperative_with_hoisted_fetch() {
        let bound = gathered_reduce_op(16, 64, 4, false);
        let kernel = emit_cuda_with_policy(&bound, &no_packed(), NumericPolicy::llama_relaxed())
            .expect("emit succeeds");
        assert_eq!(kernel.grid.block_width(), Some(WARP_SIZE));
        assert_eq!(kernel.grid.threads(), 4 * WARP_SIZE);
        assert!(kernel.source.contains("__shfl_down_sync"));
        let fetch = kernel
            .source
            .find("long long fetched0 =")
            .expect("hoisted fetch is emitted");
        let lane_loop = kernel
            .source
            .find("for (long long r = (long long)lane;")
            .expect("cooperative lane loop is emitted");
        assert!(fetch < lane_loop, "index fetch must precede the lane loop");
        assert!(kernel.source.contains("gather_base0"));
    }

    #[test]
    fn gathered_reduce_with_nonzero_reduction_stride_stays_serial() {
        let bound = gathered_reduce_op(16, 64, 4, true);
        let kernel = emit_cuda_with_policy(&bound, &no_packed(), NumericPolicy::llama_relaxed())
            .expect("emit succeeds");
        assert!(kernel.grid.block_width().is_none());
        assert_eq!(kernel.grid.threads(), 4);
        assert!(!kernel.source.contains("__shfl_down_sync"));
    }

    #[test]
    fn reduction_invariant_gathered_reduce_under_bit_exact_policy_stays_serial() {
        let bound = gathered_reduce_op(16, 64, 4, false);
        let kernel = emit_cuda(&bound, &no_packed()).expect("emit succeeds");
        assert!(kernel.grid.block_width().is_none());
        assert_eq!(kernel.grid.threads(), 4);
        assert!(!kernel.source.contains("__shfl_down_sync"));
    }

    #[test]
    fn q8_0_gathered_reduce_folds_hoisted_gather_base_into_the_lean_row_base() {
        let bound = gathered_reduce_op(16, 64, 4, false);
        let mut packed = BTreeMap::new();
        packed.insert(bound.operands()[0].0, Codec::Q8_0);
        let kernel = emit_cuda_with_policy(&bound, &packed, NumericPolicy::llama_relaxed())
            .expect("emit succeeds");
        let source = &kernel.source;
        assert_eq!(kernel.grid.block_width(), Some(WARP_SIZE));
        let fetch = source
            .find("long long gather_base0 =")
            .expect("hoisted gather base");
        let row = source
            .find("const long long row0 = u.operand_base[0] + packed_row0 * u.reduction_total + gather_base0;")
            .expect("row base carries the gather base");
        let unrolled = source
            .find("q8_0_chunk8(in0 + (off0_3 /")
            .expect("unrolled lean chunk decode");
        assert!(fetch < row && row < unrolled);
        assert!(
            !source.contains("off0 += gather_base0;"),
            "no per-chunk gather add"
        );
        assert!(
            source.contains("__ldg((const float4 *)(in1"),
            "activation read as float4"
        );
        assert!(kernel.entry.ends_with("_gid64c8_lg1"), "{}", kernel.entry);
        assert!(source.contains(&kernel.entry));
    }

    #[test]
    fn q6k_gathered_reduce_uses_the_lean_loop_with_the_gather_base_in_the_row() {
        let bound = gathered_reduce_op(16, 64, 4, false);
        let mut packed = BTreeMap::new();
        packed.insert(bound.operands()[0].0, Codec::Q6K);
        let kernel = emit_cuda_with_policy(&bound, &packed, NumericPolicy::llama_relaxed())
            .expect("emit succeeds");
        assert!(
            kernel
                .source
                .contains("packed_row0 * u.reduction_total + gather_base0;")
        );
        assert!(kernel.source.contains("q6k_chunk8(in0 + (off0_3 /"));
        assert!(!kernel.source.contains("off0 += gather_base0;"));
    }

    #[test]
    fn a_gathered_reduce_over_an_undecodable_codec_keeps_the_per_chunk_gather_add() {
        let bound = gathered_reduce_op(16, 64, 4, false);
        let mut packed = BTreeMap::new();
        packed.insert(bound.operands()[0].0, Codec::Q5K);
        let kernel = emit_cuda_with_policy(&bound, &packed, NumericPolicy::llama_relaxed())
            .expect("emit succeeds");
        assert!(kernel.source.contains("off0 += gather_base0;"));
        assert!(!kernel.source.contains("const long long row0 ="));
        assert!(kernel.entry.ends_with("_gid64c8"), "{}", kernel.entry);
    }

    #[test]
    fn an_ungathered_q8_0_reduce_keeps_its_lean_row_base_and_entry_name() {
        let bound = matmul_reduce_op(4, 256, ScalarOp::Add);
        let mut packed = BTreeMap::new();
        packed.insert(bound.operands()[0].0, Codec::Q8_0);
        let kernel = emit_cuda_with_policy(&bound, &packed, NumericPolicy::llama_relaxed())
            .expect("emit succeeds");
        assert!(kernel.source.contains(
            "    const long long row0 = u.operand_base[0] + packed_row0 * u.reduction_total;\n"
        ));
        assert!(!kernel.source.contains("gather_base"));
        assert!(kernel.entry.ends_with("_gid64c8"), "{}", kernel.entry);
    }

    #[test]
    fn q8_0_chunk_decode_is_absent_without_a_packed_operand() {
        let bound = gathered_reduce_op(16, 64, 4, false);
        let kernel = emit_cuda_with_policy(&bound, &no_packed(), NumericPolicy::llama_relaxed())
            .expect("emit succeeds");
        assert!(!kernel.source.contains("float q8_0_chunk0[8];"));
        assert!(!kernel.source.contains("q8_0_chunk8(in0"));
    }

    #[test]
    fn logical_packed_address_toggle_still_adds_hoisted_gather_base() {
        let bound = gathered_reduce_op(16, 64, 4, false);
        let kernel =
            temp_env::with_vars([("PROXIMA_CUDA_LOGICAL_PACKED_ADDRESS", Some("1"))], || {
                emit_cuda_with_policy(&bound, &no_packed(), NumericPolicy::llama_relaxed())
            })
            .expect("emit succeeds");
        assert_eq!(kernel.grid.block_width(), Some(WARP_SIZE));
        assert!(kernel.source.contains("gather_base0"));
        assert!(kernel.source.contains("off0 += gather_base0;"));
    }

    #[test]
    fn q5k_operand_emits_q5k_element_read() {
        let (bound, packed) =
            packed_elementwise_op(Codec::Q5K, Q5K_BLOCK_BYTES, Q4K_BLOCK_ELEMENTS);
        let kernel = emit_cuda(&bound, &packed).expect("emit succeeds");
        assert!(kernel.source.contains("q5k_element(in0"));
    }

    #[test]
    fn q6k_operand_emits_q6k_element_read() {
        let (bound, packed) =
            packed_elementwise_op(Codec::Q6K, Q6K_BLOCK_BYTES, Q4K_BLOCK_ELEMENTS);
        let kernel = emit_cuda(&bound, &packed).expect("emit succeeds");
        assert!(kernel.source.contains("q6k_element(in0"));
    }

    #[test]
    fn q8_0_operand_emits_q8_0_element_read() {
        let (bound, packed) =
            packed_elementwise_op(Codec::Q8_0, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMENTS);
        let kernel = emit_cuda(&bound, &packed).expect("emit succeeds");
        assert!(kernel.source.contains("q8_0_element(in0"));
    }

    #[test]
    fn q4_0_operand_emits_q4_0_element_read() {
        let (bound, packed) =
            packed_elementwise_op(Codec::Q4_0, Q4_0_BLOCK_BYTES, Q4_0_BLOCK_ELEMENTS);
        let kernel = emit_cuda(&bound, &packed).expect("emit succeeds");
        assert!(kernel.source.contains("q4_0_element(in0"));
    }

    #[test]
    fn bfloat16_operand_emits_bf16_element_read() {
        let (bound, packed) = packed_elementwise_op(
            Codec::BFloat16,
            BFLOAT16_BLOCK_BYTES,
            BFLOAT16_BLOCK_ELEMENTS,
        );
        let kernel = emit_cuda(&bound, &packed).expect("emit succeeds");
        assert!(kernel.source.contains("bf16_element(in0"));
    }

    #[test]
    fn preamble_always_carries_every_codec_unpack_function() {
        let bound = elementwise_tanh_op(4);
        let kernel = emit_cuda(&bound, &no_packed()).expect("emit succeeds");
        assert!(kernel.source.contains("q4k_element"));
        assert!(kernel.source.contains("q5k_element"));
        assert!(kernel.source.contains("q6k_element"));
        assert!(kernel.source.contains("q8_0_element"));
        assert!(kernel.source.contains("q4_0_element"));
        assert!(kernel.source.contains("bf16_element"));
    }

    #[test]
    fn an_index_op_reading_a_wide_operand_emits_without_a_refusal_or_a_cast() {
        let wide_dtype = elementwise_tanh_op(4).dtype;
        let mut program = Vec::new();
        let source = append(
            &mut program,
            Op::Input {
                dtype: wide_dtype,
                shape: vec![Extent::Static(8)],
                name: None,
            },
        );
        let computed = append(
            &mut program,
            Op::Elementwise {
                dtype: index_dtype(),
                body: ScalarOp::Tanh,
                operands: vec![(source, IndexMap::Affine(map::projection(1, &[0])))],
                name: None,
            },
        );
        let shapes = infer(&program, &[]).expect("infer succeeds");
        let bound = bind(&program, &shapes, &[computed], NumericPolicy::default())
            .expect("bind succeeds")
            .remove(0);
        let own =
            type_token(Target::CUDA, bound.node, bound.dtype).expect("the index dtype has a token");
        let operand =
            type_token(Target::CUDA, source, wide_dtype).expect("the operand dtype has a token");
        assert_eq!(
            own, operand,
            "the index and operand dtypes share one device scalar"
        );

        let kernel =
            emit_cuda_for_program(&program, &bound, &no_packed(), NumericPolicy::default())
                .expect("an index op reading a wide operand is not refused");

        assert!(
            kernel.source.contains("scratch[0] = in0[off0];"),
            "{}",
            kernel.source
        );
    }

    fn half_width_tanh_op() -> BoundOp {
        let mut program = Vec::new();
        let source = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT16,
                shape: vec![Extent::Static(4)],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT16,
                body: ScalarOp::Tanh,
                operands: vec![(source, IndexMap::Affine(map::projection(1, &[0])))],
                name: None,
            },
        );
        let shapes = infer(&program, &[]).expect("infer succeeds");
        let bound = bind(
            &program,
            &shapes,
            &[NodeId((program.len() - 1) as u32)],
            proxima_numeric::NumericPolicy::default(),
        )
        .expect("bind succeeds");
        bound.into_iter().next().expect("one bound op")
    }

    #[test]
    fn a_float16_node_pulls_in_the_half_header() {
        let bound = half_width_tanh_op();
        let kernel = emit_cuda(&bound, &no_packed()).expect("emit succeeds");
        assert!(kernel.source.contains("#include <cuda_fp16.h>"));
        assert!(kernel.source.contains("__half"));
    }

    #[test]
    fn an_operand_of_another_dtype_is_declared_in_its_producers_scalar_and_converted_on_read() {
        let bound = half_width_tanh_op();
        let producer = bound.operands()[0].0;
        let wider = elementwise_tanh_op(4).dtype;
        let table = OperandDtypes::from([(producer, wider)]);
        let own =
            type_token(Target::CUDA, bound.node, bound.dtype).expect("the op dtype has a token");
        let operand =
            type_token(Target::CUDA, producer, wider).expect("the operand dtype has a token");
        assert_ne!(
            own, operand,
            "the pair must render as different scalars to need a conversion"
        );

        let kernel = emit_cuda_with_operand_dtypes(
            &bound,
            &no_packed(),
            NumericPolicy::default(),
            EmitDevice::default(),
            &table,
        )
        .expect("a mixed-dtype operand converts instead of being refused");

        assert!(
            kernel
                .source
                .contains(&format!("const {operand}* __restrict__ in0")),
            "{}",
            kernel.source
        );
        assert!(
            kernel
                .source
                .contains(&format!("scratch[0] = ({own})in0[off0];")),
            "{}",
            kernel.source
        );
    }

    #[test]
    fn the_operand_dtype_table_changes_the_entry_name_so_compiled_modules_never_collide() {
        let bound = half_width_tanh_op();
        let table = OperandDtypes::from([(bound.operands()[0].0, elementwise_tanh_op(4).dtype)]);
        let converted = emit_cuda_with_operand_dtypes(
            &bound,
            &no_packed(),
            NumericPolicy::default(),
            EmitDevice::default(),
            &table,
        )
        .expect("the converting kernel emits");
        let plain = emit_cuda(&bound, &no_packed()).expect("the unconverted kernel emits");
        assert_ne!(converted.entry, plain.entry);
    }

    #[test]
    fn an_operand_the_table_names_in_the_ops_own_dtype_adds_no_cast() {
        let bound = half_width_tanh_op();
        let table = OperandDtypes::from([(bound.operands()[0].0, bound.dtype)]);
        let kernel = emit_cuda_with_operand_dtypes(
            &bound,
            &no_packed(),
            NumericPolicy::default(),
            EmitDevice::default(),
            &table,
        )
        .expect("a same-dtype operand emits");
        let plain = emit_cuda(&bound, &no_packed()).expect("the plain kernel emits");
        assert_eq!(kernel.source, plain.source);
        assert_eq!(kernel.entry, plain.entry);
    }

    #[test]
    fn an_unsupported_dtype_is_rejected() {
        let mut program = Vec::new();
        let source = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT64,
                shape: vec![Extent::Static(4)],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT64,
                body: ScalarOp::Tanh,
                operands: vec![(source, IndexMap::Affine(map::projection(1, &[0])))],
                name: None,
            },
        );
        let shapes = infer(&program, &[]).expect("infer succeeds");
        let bound = bind(
            &program,
            &shapes,
            &[NodeId((program.len() - 1) as u32)],
            proxima_numeric::NumericPolicy::default(),
        )
        .expect("bind succeeds");
        let bound = bound.into_iter().next().expect("one bound op");
        let error = emit_cuda(&bound, &no_packed()).expect_err("f64 is rejected");
        assert!(matches!(error, EmitError::UnsupportedDType { .. }));
    }

    #[test]
    fn render_reduce_rejects_an_elementwise_bound_op() {
        let bound = elementwise_tanh_op(8);
        let error = render_reduce(
            Target::CUDA,
            &bound,
            "entry",
            &[None],
            NumericPolicy::bit_exact(),
            EmitDevice::default(),
            None,
            &[],
        )
        .expect_err("an elementwise chain is not a Reduce fold");
        assert!(matches!(
            error,
            EmitError::RenderKindMismatch {
                expected: "keep::reduce fold",
                found: "elementwise",
                ..
            }
        ));
    }

    /// `bind::BoundOpKind::Reduce::epilogue_broadcast_axes`'s own doc: a
    /// non-empty value is the RMSNorm-shaped "broadcast-reduce" epilogue
    /// (`x * inv_rms`, re-broadcasting the fold's scalar back over the
    /// reduced axis). CUDA now widens the epilogue/output ABI to full rank
    /// and emits the per-lane broadcast write loop.
    #[test]
    fn render_reduce_emits_a_broadcast_reduce_epilogue() {
        let mut bound = matmul_reduce_op(4, 8, ScalarOp::Add);
        let BoundOpKind::Reduce {
            epilogue_broadcast_axes,
            ..
        } = &mut bound.kind
        else {
            panic!("matmul_reduce_op always builds a Keep::Reduce fold")
        };
        epilogue_broadcast_axes.push(1);

        let (source, _) = render_reduce(
            Target::CUDA,
            &bound,
            "entry",
            &[None],
            NumericPolicy::llama_relaxed(),
            EmitDevice::default(),
            None,
            &[],
        )
        .expect("broadcast emits");
        assert!(source.contains("broadcast_out_strides[2]"));
        assert!(source.contains("broadcast_full_coord[1]"));
        assert!(
            source.contains("    accumulator = __shfl_sync(PROXIMA_ALL_LANES, accumulator, 0);\n")
        );
        assert!(
            !source.contains("    __shfl_sync(PROXIMA_ALL_LANES, accumulator, 0);\n"),
            "the broadcast must assign its result; a bare shuffle leaves lanes 1..31 holding partial sums"
        );

        let (hip_source, _) = render_reduce(
            Target::HIP,
            &bound,
            "entry",
            &[None],
            NumericPolicy::llama_relaxed(),
            EmitDevice::default(),
            None,
            &[],
        )
        .expect("hip broadcast emits");
        assert!(hip_source.contains("#define PROXIMA_ALL_LANES 0xffffffffffffffffull"));
        assert!(
            hip_source
                .contains("    accumulator = __shfl_sync(PROXIMA_ALL_LANES, accumulator, 0);\n")
        );
        assert!(!hip_source.contains("    __shfl_sync(PROXIMA_ALL_LANES, accumulator, 0);\n"));

        let kernel = emit_cuda_with_policy(&bound, &no_packed(), NumericPolicy::llama_relaxed())
            .expect("broadcast kernel emits");
        assert_eq!(kernel.grid.threads(), 4 * WARP_SIZE);
        let uniforms = pack_cuda_uniforms(&bound).expect("broadcast uniforms pack");
        assert_eq!(
            i64::from_ne_bytes(uniforms[..8].try_into().expect("i64 output total")),
            32
        );
    }

    /// A broadcast-epilogue reduce over one row (the decode-shaped RMSNorm) is
    /// latency-bound on a single warp, so it takes a whole block and combines
    /// the warps' partials through shared memory.
    #[test]
    fn a_single_row_broadcast_reduce_takes_a_whole_block() {
        let mut bound = matmul_reduce_op(1, 1024, ScalarOp::Add);
        let BoundOpKind::Reduce {
            epilogue_broadcast_axes,
            ..
        } = &mut bound.kind
        else {
            panic!("matmul_reduce_op always builds a Keep::Reduce fold")
        };
        epilogue_broadcast_axes.push(1);

        let kernel = emit_cuda_with_policy(&bound, &no_packed(), NumericPolicy::llama_relaxed())
            .expect("broadcast kernel emits");

        assert_eq!(
            kernel.grid.block_width(),
            Some(1024 / BLOCK_REDUCE_ELEMENTS_PER_THREAD)
        );
        assert_eq!(
            kernel.grid.threads(),
            1024 / BLOCK_REDUCE_ELEMENTS_PER_THREAD
        );
        assert!(
            kernel
                .source
                .contains("__shared__ float warp_partials[32];")
        );
        assert!(
            kernel
                .source
                .contains("long long output_index = (long long)blockIdx.x;")
        );
    }

    #[test]
    fn a_multi_row_broadcast_reduce_keeps_one_warp_per_row() {
        let mut bound = matmul_reduce_op(5, 1024, ScalarOp::Add);
        let BoundOpKind::Reduce {
            epilogue_broadcast_axes,
            ..
        } = &mut bound.kind
        else {
            panic!("matmul_reduce_op always builds a Keep::Reduce fold")
        };
        epilogue_broadcast_axes.push(1);

        let kernel = emit_cuda_with_policy(&bound, &no_packed(), NumericPolicy::llama_relaxed())
            .expect("broadcast kernel emits");

        assert_eq!(kernel.grid.block_width(), Some(WARP_SIZE));
        assert_eq!(kernel.grid.threads(), 5 * WARP_SIZE);
    }

    #[test]
    fn a_rank_one_packed_reduce_hoists_row_bases_and_decodes_unrolled_chunks() {
        for (codec, name) in [
            (Codec::Q8_0, "q8_0"),
            (Codec::Q4K, "q4k"),
            (Codec::Q1_0, "q1_0"),
            (Codec::Q2_0, "q2_0"),
            (Codec::Pq2_0, "q2_0"),
        ] {
            let bound = matmul_reduce_op(4, 256, ScalarOp::Add);
            let mut packed = BTreeMap::new();
            packed.insert(bound.operands()[0].0, codec);

            let kernel = emit_cuda_with_policy(&bound, &packed, NumericPolicy::llama_relaxed())
                .expect("emit succeeds");

            assert!(
                kernel.source.contains("const long long row0 ="),
                "{name} row base"
            );
            assert!(
                kernel
                    .source
                    .contains(&format!("{name}_chunk8(in0 + (off0_3 /")),
                "{name} unrolled chunk decode"
            );
            assert!(
                !kernel.source.contains("remaining_r"),
                "{name} rank-1 reduction needs no coordinate decomposition"
            );
        }
    }

    #[test]
    fn render_scan_rejects_an_elementwise_bound_op() {
        let bound = elementwise_tanh_op(8);
        let error = render_scan(Target::CUDA, &bound, "entry", &[None])
            .expect_err("an elementwise chain is not a Reduce fold");
        assert!(matches!(
            error,
            EmitError::RenderKindMismatch {
                expected: "keep::scan fold",
                found: "elementwise",
                ..
            }
        ));
    }

    #[test]
    fn shuffle_combine_expr_rejects_a_non_cooperative_reduce_op() {
        let bound = matmul_reduce_op(4, 8, ScalarOp::Subtract);
        let error = shuffle_combine_expr(bound.node, ScalarOp::Subtract, "accumulator", "shuffled")
            .expect_err("subtract is not associative-commutative");
        assert!(matches!(
            error,
            EmitError::NonCooperativeReduceOp { op: "subtract", .. }
        ));
    }

    /// `row_sum(lhs)[rows] + bias[rows]` -- the smallest program
    /// `reduce_epilogue_candidates` (`proxima-tensor/src/bind.rs`) fuses: a
    /// sole `Add` elementwise consumer, over the reduce's own output shape,
    /// with an identity map on both operands. Structural (`ROW 294`) proof
    /// that CUDA renders the fused write text ROW 294 found this crate
    /// rejecting outright -- no CUDA toolchain on this host means this
    /// asserts source STRUCTURE only (the module doc's own "No CUDA
    /// toolchain" note), never numeric parity.
    #[cfg(feature = "reduce-epilogue-fusion")]
    fn row_sum_plus_bias_op(rows: u32, cols: u32) -> BoundOp {
        let mut program = Vec::new();
        let lhs = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(rows), Extent::Static(cols)],
                name: None,
            },
        );
        let reduce = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: lhs,
                in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
                out_map: IndexMap::Affine(map::projection(2, &[0])),
                keep: Keep::Reduce,
                name: Some("row_sum".into()),
            }),
        );
        let bias = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(rows)],
                name: None,
            },
        );
        let consumer = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: vec![
                    (reduce, IndexMap::Affine(map::projection(1, &[0]))),
                    (bias, IndexMap::Affine(map::projection(1, &[0]))),
                ],
                name: None,
            },
        );
        let shapes = infer(&program, &[]).expect("infer succeeds");
        let bound = bind(
            &program,
            &shapes,
            &[consumer],
            proxima_numeric::NumericPolicy::default(),
        )
        .expect("bind succeeds");
        bound
            .into_iter()
            .next()
            .expect("fusion collapses to one bound op")
    }

    #[test]
    #[cfg(feature = "reduce-epilogue-fusion")]
    fn a_fused_reduce_plus_bias_epilogue_renders_the_epilogue_write_in_cuda_c() {
        let bound = row_sum_plus_bias_op(4, 8);
        let BoundOpKind::Reduce {
            epilogue_operands, ..
        } = &bound.kind
        else {
            panic!("row_sum_plus_bias_op must bind to a Reduce");
        };
        assert_eq!(
            epilogue_operands.len(),
            1,
            "the bias consumer must fuse into the reduce's own epilogue"
        );

        let kernel = emit_cuda(&bound, &no_packed()).expect("emit succeeds");
        assert!(
            kernel.source.contains("epi_scratch"),
            "fused epilogue must declare its own scratch array: {}",
            kernel.source
        );
        assert!(
            kernel.source.contains("const float* __restrict__ epi0"),
            "the bias operand must bind as its own epi0 buffer: {}",
            kernel.source
        );
        assert!(
            kernel.source.contains("u.epilogue_operand_base[0]"),
            "the epilogue operand's offset must read the uniforms epilogue table: {}",
            kernel.source
        );
        assert_eq!(
            kernel.bindings.len(),
            4,
            "lhs, bias, output, uniforms -- one binding per `all_read_sources` \
             entry plus output and uniforms: {:?}",
            kernel.bindings
        );
    }

    #[test]
    #[cfg(feature = "reduce-epilogue-fusion")]
    fn a_fused_reduce_epilogue_gives_a_distinct_entry_name_from_the_bare_reduce() {
        let fused = row_sum_plus_bias_op(4, 8);
        let bare = matmul_reduce_op(4, 8, ScalarOp::Add);
        let packed = no_packed();
        let policy = NumericPolicy::default();
        assert_ne!(
            entry_name(
                Target::CUDA,
                &fused,
                &packed,
                &[],
                policy,
                EmitDevice::default()
            ),
            entry_name(
                Target::CUDA,
                &bare,
                &packed,
                &[],
                policy,
                EmitDevice::default()
            ),
            "a fused epilogue must never collide with the bare reduce's cache key \
             (crate::wgpu_driver::pipeline_for's own caching-by-name hazard)"
        );
    }

    /// This census's own finding: `packed_element_expr` (this module's own
    /// codec-dependent body renderer) already emitted a distinct body per
    /// codec, but `entry_name` never said so before `crate::identity::
    /// kernel_identity` folded the codec digits in for every language. A
    /// future CUDA driver keying a kernel cache on this name alone would
    /// have reused a `Q4_K`-compiled kernel's body against `Q5_K` bytes.
    #[test]
    fn packed_codec_changes_emitted_source_and_the_entry_name() {
        let bound = matmul_reduce_op(4, 256, ScalarOp::Add);
        let weight_node = bound.operands()[0].0;

        let mut q4k = PackedOperands::new();
        q4k.insert(weight_node, Codec::Q4K);
        let mut q5k = PackedOperands::new();
        q5k.insert(weight_node, Codec::Q5K);

        let kernel_q4k = emit_cuda(&bound, &q4k).expect("q4k emits");
        let kernel_q5k = emit_cuda(&bound, &q5k).expect("q5k emits");

        assert!(kernel_q4k.source.contains("packed_row0"));
        assert!(
            kernel_q4k
                .source
                .contains("u.operand_base[0] + packed_row0 * u.reduction_total + r")
        );

        assert_ne!(
            kernel_q4k.source, kernel_q5k.source,
            "packed_element_expr must render a distinct body per codec"
        );
        assert_ne!(
            kernel_q4k.entry, kernel_q5k.entry,
            "two operands differing only in packed codec must never share one compiled kernel name"
        );
    }

    #[test]
    fn a_cooperative_grid_past_a_32_bit_thread_index_is_emitted_with_a_64_bit_gid() {
        let bound = matmul_reduce_op(200_000_000, 4096, ScalarOp::Add);

        let kernel = emit_cuda_with_policy(&bound, &no_packed(), NumericPolicy::llama_relaxed())
            .expect("200M cooperative rows emit");

        assert_eq!(kernel.grid.threads(), 200_000_000 * WARP_SIZE);
        assert!(kernel.grid.threads() > u64::from(u32::MAX));
        assert_eq!(kernel.grid.blocks(), 200_000_000);
        assert!(
            kernel
                .source
                .contains("long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;"),
            "{}",
            kernel.source
        );
    }

    #[test]
    fn a_grid_with_more_blocks_than_the_x_dimension_holds_is_rejected_instead_of_truncated() {
        let bound = matmul_reduce_op(u32::MAX, 4096, ScalarOp::Add);

        let rejected = emit_cuda_with_policy(&bound, &no_packed(), NumericPolicy::llama_relaxed());

        assert!(
            matches!(
                rejected,
                Err(EmitError::GridExceedsThreadIndex { threads, limit, .. })
                    if threads == u64::from(u32::MAX) * WARP_SIZE
                        && limit == u64::from(i32::MAX as u32) * WARP_SIZE
            ),
            "4294967295 warp-wide blocks exceed gridDim.x = 2^31 - 1: {rejected:?}"
        );
    }

    #[test]
    fn a_default_width_grid_counts_its_blocks_at_the_default_block_width() {
        let grid = CudaGridSpec::launch(NodeId(1), 1_000, None, "test").expect("nonzero threads");

        assert_eq!(grid.block_width_or_default(), DEFAULT_BLOCK_WIDTH);
        assert_eq!(grid.blocks(), 4);
    }

    #[test]
    fn the_entry_name_carries_the_index_form_so_a_stale_module_cannot_be_served() {
        let kernel = emit_cuda(&elementwise_tanh_op(8), &no_packed()).expect("emits");

        assert!(kernel.entry.ends_with("_gid64c8"), "{}", kernel.entry);
        assert!(
            kernel.source.contains(&kernel.entry),
            "the name a driver keys its compiled module on is the name the source declares"
        );
        assert!(
            kernel
                .source
                .contains("(long long)blockIdx.x * (long long)blockDim.x")
        );
    }
}

// HIP is a source-compatible dialect of CUDA's kernel language, so ROCm is a
// second `Target` for the renderer above, never a second renderer.

/// The AMD wavefront width every CDNA part runs at. Emitted lane arithmetic
/// is built for this width unless the caller names [`HipWave::Wave32`].
pub const HIP_WAVE64: u64 = target::HIP_WAVE64;

/// One compiled HIP kernel: `source` is HIP C++, `entry` is the
/// `extern "C" __global__` symbol, `bindings` is the buffer-index -> data map
/// a driver binds before launch, and `grid` is the launch geometry.
///
/// The payload type is shared with the CUDA dialect ([`CudaKernel`]) because the
/// shape is target-neutral; only the
/// text inside differs. A caller that stores both in one table should key on
/// `entry`, which carries the dialect and wave width.
pub type HipKernel = CudaKernel;

/// One HIP launch: how many threads, and the block width a cooperative
/// reduce pins.
pub type HipGridSpec = CudaGridSpec;

/// Lanes per HIP wavefront.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HipWave {
    /// 64 lanes: CDNA / `gfx9`, the default for a ROCm server part.
    #[default]
    Wave64,
    /// 32 lanes: RDNA / `gfx10+` and the Radeon workstation parts.
    Wave32,
}

impl HipWave {
    /// The wave for a lane count a device or config reports; `None` for any
    /// width the emitter is not built for.
    #[must_use]
    pub const fn from_lanes(lanes: u64) -> Option<Self> {
        match lanes {
            HIP_WAVE64 => Some(HipWave::Wave64),
            32 => Some(HipWave::Wave32),
            _ => None,
        }
    }

    #[must_use]
    pub const fn lanes(self) -> u64 {
        match self {
            HipWave::Wave64 => HIP_WAVE64,
            HipWave::Wave32 => 32,
        }
    }

    const fn target(self) -> Target {
        Target::hip_wave(self.lanes())
    }
}

/// Emits a HIP C++ kernel from a bound [`BoundOp`] — the ROCm counterpart of
/// [`crate::cuda::emit_cuda`]. Target is [`HipWave::Wave64`], the CDNA
/// width; use [`emit_hip_at_wave`] for an RDNA part.
///
/// # Scope
///
/// The generic paths [`emit_cuda`] documents: elementwise, the serial and
/// wave-cooperative `Keep::Reduce` folds, `Keep::Scan`, `Iota`, `Constant`,
/// `MoeTopK`, gather with the same `atomicOr` fault slot, and every packed
/// codec. Refused rather than mis-rendered: `CachedAttention` (its bodies
/// hardwire a 32-lane sub-warp), `BlockQuantize`, the `mma.sync` GEMM, the
/// staged matvec, the row-tiled reduce and the split-KV attention (inline
/// card assembly), and the kinds `emit_cuda` refuses too.
///
/// # Errors
/// [`EmitError::UnsupportedDType`] for anything but the float element types,
/// [`EmitError::CudaUnsupportedOpKind`] for the kinds this target refuses, and
/// the same structural errors [`emit_cuda`] returns for a malformed body.
///
/// # Examples
///
/// ```
/// use proxima_numeric::DType;
/// use proxima_tensor::{Extent, IndexMap, Op, ScalarOp, append, map};
///
/// let mut program = Vec::new();
/// let source = append(
///     &mut program,
///     Op::Input {
///         dtype: DType::FLOAT32,
///         shape: vec![Extent::Static(4)],
///         name: None,
///     },
/// );
/// let activated = append(
///     &mut program,
///     Op::Elementwise {
///         dtype: DType::FLOAT32,
///         body: ScalarOp::Tanh,
///         operands: vec![(source, IndexMap::Affine(map::projection(1, &[0])))],
///         name: None,
///     },
/// );
///
/// let shapes = proxima_tensor::infer(&program, &[])?;
/// let bound_ops = proxima_tensor::bind(
///     &program,
///     &shapes,
///     &[activated],
///     proxima_numeric::NumericPolicy::default(),
/// )?;
/// let packed_operands = omega::PackedOperands::new();
/// let kernel = omega::cuda::emit_hip(&bound_ops[0], &packed_operands)?;
/// assert!(kernel.source.contains("#include <hip/hip_fp16.h>"));
/// assert!(kernel.source.contains("extern \"C\" __global__"));
/// assert!(kernel.source.contains("tanhf("));
/// assert!(kernel.entry.contains("omega_hip"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn emit_hip(
    resolved: &BoundOp,
    packed_operands: &PackedOperands,
) -> Result<HipKernel, EmitError> {
    emit_hip_at_wave(
        HipWave::Wave64,
        resolved,
        packed_operands,
        NumericPolicy::default(),
        EmitDevice::default(),
        &OperandDtypes::new(),
    )
}

/// [`emit_hip`] for an explicit wavefront width and the operand-dtype table of the program the op
/// came from ([`crate::operand_dtypes`]): an op that reads a node another op narrowed to half must
/// see that node's dtype, or it reads two-byte values as four-byte ones. Plans emit through the
/// shared executor, which always passes the table; [`emit_hip`] is the table-free wave-64 single-op
/// form. A policy that admits no rewrite renders the serial fold; the cooperative wave fold is
/// selected only when [`proxima_numeric::admit`] grants `NumericRewrite::TreeReduce`.
///
/// # Errors
/// As [`emit_hip`].
pub fn emit_hip_at_wave(
    wave: HipWave,
    resolved: &BoundOp,
    packed_operands: &PackedOperands,
    numeric_policy: NumericPolicy,
    device: EmitDevice,
    operand_dtypes: &OperandDtypes,
) -> Result<HipKernel, EmitError> {
    emit_on_target(
        wave.target(),
        resolved,
        packed_operands,
        numeric_policy,
        device,
        operand_dtypes,
    )
}

#[cfg(test)]
mod rocm_tests {
    use alloc::vec;
    use proxima_numeric::DType;
    use proxima_tensor::{
        Extent, IndexMap, Keep, Op, Reduce, ReduceInit, ScalarOp, append, bind, infer, map,
    };

    use super::*;

    fn elementwise_tanh() -> BoundOp {
        let mut program = Vec::new();
        let source = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(64)],
                name: None,
            },
        );
        let activated = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Tanh,
                operands: vec![(source, IndexMap::Affine(map::projection(1, &[0])))],
                name: None,
            },
        );
        let shapes = infer(&program, &[]).expect("the program has static shapes");
        bind(&program, &shapes, &[activated], NumericPolicy::default())
            .expect("binding an elementwise op succeeds")
            .remove(0)
    }

    fn matmul_reduce(rows: u32, columns: u32) -> BoundOp {
        let mut program = Vec::new();
        let weights = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(rows), Extent::Static(columns)],
                name: None,
            },
        );
        let reduced = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: weights,
                in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
                out_map: IndexMap::Affine(map::projection(2, &[0])),
                keep: Keep::Reduce,
                name: Some("row_sum".into()),
            }),
        );
        let shapes = infer(&program, &[]).expect("the program has static shapes");
        bind(
            &program,
            &shapes,
            &[reduced],
            NumericPolicy::llama_relaxed(),
        )
        .expect("binding a reduce succeeds")
        .remove(0)
    }

    fn no_packed() -> PackedOperands {
        PackedOperands::new()
    }

    fn emit_hip_under(
        bound: &BoundOp,
        numeric_policy: NumericPolicy,
    ) -> Result<HipKernel, EmitError> {
        emit_hip_at_wave(
            HipWave::Wave64,
            bound,
            &no_packed(),
            numeric_policy,
            EmitDevice::default(),
            &OperandDtypes::new(),
        )
    }

    #[test]
    fn emits_hip_headers_and_never_a_nvidia_header() {
        let kernel = emit_hip(&elementwise_tanh(), &no_packed()).expect("elementwise hip emits");

        assert!(kernel.source.contains("#include <hip/hip_fp16.h>"));
        assert!(!kernel.source.contains("cuda_fp16.h"));
        assert!(!kernel.source.contains("cuda_runtime.h"));
        assert!(kernel.source.contains("extern \"C\" __global__ void"));
        assert!(kernel.source.contains("tanhf("));
    }

    #[test]
    fn entry_name_carries_the_dialect_so_a_cuda_module_cannot_be_served() {
        let bound = elementwise_tanh();
        let hip = emit_hip(&bound, &no_packed()).expect("hip emits");
        let cuda = emit_cuda(&bound, &no_packed()).expect("cuda emits");

        assert!(hip.entry.contains("omega_hip"));
        assert!(hip.entry.ends_with("_hip_gid64c8"));
        assert!(!hip.entry.contains("omega_cuda"));
        assert!(cuda.entry.contains("omega_cuda"));
        assert_ne!(hip.entry, cuda.entry);
    }

    #[test]
    fn hip_text_refuses_to_run_at_another_wave_width_than_it_was_built_for() {
        for wave in [HipWave::Wave32, HipWave::Wave64] {
            let lanes = wave.lanes();
            let kernel = emit_hip_at_wave(
                wave,
                &matmul_reduce(4, 4096),
                &no_packed(),
                NumericPolicy::llama_relaxed(),
                EmitDevice::default(),
                &OperandDtypes::new(),
            )
            .expect("reduce hip emits");

            let build_guard = format!(
                "#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != {lanes}\n#error \"omega HIP text built for {lanes}-lane waves\"\n#endif\n"
            );
            assert!(
                kernel.source.contains(&build_guard),
                "{lanes}-lane text carries the build-time guard"
            );
            assert!(
                kernel
                    .source
                    .contains(&format!("if (warpSize != {lanes}) {{ __builtin_trap(); }}")),
                "{lanes}-lane text traps at kernel entry on another width"
            );
        }
    }

    #[test]
    fn cuda_text_carries_no_hip_wave_guard() {
        let kernel = emit_cuda_with_policy(
            &matmul_reduce(4, 4096),
            &no_packed(),
            NumericPolicy::llama_relaxed(),
        )
        .expect("reduce cuda emits");

        assert!(!kernel.source.contains("__AMDGCN_WAVEFRONT_SIZE"));
        assert!(!kernel.source.contains("warpSize"));
    }

    #[test]
    fn wave64_reduce_folds_the_full_wavefront() {
        let kernel = emit_hip_under(&matmul_reduce(4, 4096), NumericPolicy::llama_relaxed())
            .expect("reduce hip emits");

        assert!(
            kernel
                .source
                .contains("#define PROXIMA_ALL_LANES 0xffffffffffffffffull")
        );
        assert!(
            kernel
                .source
                .contains("__shfl_down_sync(PROXIMA_ALL_LANES,")
        );
        assert!(
            kernel
                .source
                .contains("for (int shift = 32; shift > 0; shift >>= 1)")
        );
        assert!(kernel.source.contains("(gid % 64)"));
        assert_eq!(kernel.grid.block_width(), Some(64));
        assert_eq!(kernel.grid.threads(), 4 * 64);
        assert!(!kernel.source.contains("0xffffffffu"));
    }

    #[test]
    fn wave32_reduce_folds_half_the_wavefront_and_names_its_width() {
        let bound = matmul_reduce(4, 4096);
        let kernel = emit_hip_at_wave(
            HipWave::Wave32,
            &bound,
            &no_packed(),
            NumericPolicy::llama_relaxed(),
            EmitDevice::default(),
            &OperandDtypes::new(),
        )
        .expect("wave32 hip emits");

        assert!(
            kernel
                .source
                .contains("#define PROXIMA_ALL_LANES 0xffffffffull")
        );
        assert!(!kernel.source.contains("0xffffffffu,"));
        assert_eq!(emitted_mask_argument(&kernel.source), "PROXIMA_ALL_LANES");
        assert!(
            kernel
                .source
                .contains("__shfl_down_sync(PROXIMA_ALL_LANES,")
        );
        assert!(
            kernel
                .source
                .contains("for (int shift = 16; shift > 0; shift >>= 1)")
        );
        assert!(kernel.entry.ends_with("_hip_w32_gid64c8"));
        assert_eq!(kernel.grid.block_width(), Some(32));
    }

    /// HIP's `_sync` shuffles take a 64-bit mask on both wavefront widths; a 32-lane wave sets 32
    /// lanes in that 64-bit word rather than falling back to CUDA's 32-bit `unsigned int`.
    #[test]
    fn every_hip_wavefront_width_emits_a_64_bit_shuffle_mask() {
        let bound = matmul_reduce(4, 4096);
        assert_eq!(Target::hip_wave(32).lane_mask_literal(), "0xffffffffull");
        assert_eq!(
            Target::hip_wave(64).lane_mask_literal(),
            "0xffffffffffffffffull"
        );
        assert_eq!(Target::CUDA.lane_mask_literal(), "0xffffffffu");

        for wave in [HipWave::Wave32, HipWave::Wave64] {
            let kernel = emit_hip_at_wave(
                wave,
                &bound,
                &no_packed(),
                NumericPolicy::llama_relaxed(),
                EmitDevice::default(),
                &OperandDtypes::new(),
            )
            .expect("hip reduce emits");
            let expected = match wave {
                HipWave::Wave32 => "#define PROXIMA_ALL_LANES 0xffffffffull",
                HipWave::Wave64 => "#define PROXIMA_ALL_LANES 0xffffffffffffffffull",
            };
            assert!(
                kernel.source.contains(expected),
                "{wave:?} must spell a 64-bit mask"
            );
            assert_eq!(
                kernel.source.matches("0xffffffff").count(),
                1,
                "{wave:?} binds the literal once, in the preamble"
            );
            assert_eq!(emitted_mask_argument(&kernel.source), "PROXIMA_ALL_LANES");
            assert!(
                kernel.source.matches("PROXIMA_ALL_LANES").count() >= 2,
                "the preamble binding and the shuffle call both name the mask"
            );
        }
    }

    #[test]
    fn the_default_policy_is_bit_exact_so_the_default_emit_stays_serial() {
        let bound = matmul_reduce(4, 4096);
        let kernel = emit_hip(&bound, &no_packed()).expect("hip emits");

        assert!(!kernel.source.contains("__shfl_down_sync"));
        assert!(kernel.grid.block_width().is_none());
    }

    #[test]
    fn bit_exact_policy_keeps_the_serial_fold() {
        let bound = matmul_reduce(4, 8);
        let kernel =
            emit_hip_under(&bound, NumericPolicy::bit_exact()).expect("hip emits under bit-exact");

        assert!(!kernel.source.contains("__shfl_down_sync"));
        assert!(kernel.grid.block_width().is_none());
    }

    #[test]
    fn different_extents_with_the_same_structure_emit_identical_source() {
        let policy = NumericPolicy::llama_relaxed();
        let small = emit_hip_under(&matmul_reduce(4, 512), policy).expect("small emits");
        let large = emit_hip_under(&matmul_reduce(4, 4096), policy).expect("large emits");

        assert_eq!(
            small.source, large.source,
            "extents reach a HIP kernel only through uniforms and the launch grid"
        );
        assert_eq!(small.entry, large.entry);
    }

    #[test]
    fn cached_attention_is_refused_rather_than_rendered_at_the_wrong_width() {
        let bound = elementwise_tanh();
        let mut attention = bound.clone();
        attention.kind = proxima_tensor::BoundOpKind::CachedAttention {
            operands: Vec::new(),
            query_rows: 1,
            cached_key_rows: 0,
            new_key_rows: 1,
            kv_heads: 1,
            query_groups: 1,
            head_dim: 128,
            rotary_dim: 128,
            scale: 0.088,
            cached_lower_inclusive: 0,
            new_upper_inclusive: 0,
            arithmetic: Default::default(),
            attention_sink: false,
            planes: proxima_tensor::bind::ScorePlanes::Paired,
        };

        let error = emit_hip(&attention, &no_packed()).expect_err("attention is refused");
        match error {
            EmitError::CudaUnsupportedOpKind { kind, .. } => {
                assert_eq!(kind, "cached_attention_on_this_target");
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn a_cached_attention_sink_is_refused_on_cuda_and_never_rendered_without_it() {
        let mut attention = elementwise_tanh();
        attention.kind = proxima_tensor::BoundOpKind::CachedAttention {
            operands: Vec::new(),
            query_rows: 1,
            cached_key_rows: 8,
            new_key_rows: 1,
            kv_heads: 1,
            query_groups: 1,
            head_dim: 128,
            rotary_dim: 128,
            scale: 0.088,
            cached_lower_inclusive: i64::MIN,
            new_upper_inclusive: 0,
            arithmetic: Default::default(),
            attention_sink: true,
            planes: proxima_tensor::bind::ScorePlanes::Paired,
        };
        let kind = attention.kind.clone();
        assert!(cuda_cached_attention_class(&kind).is_none());
        match emit_hip(&attention, &no_packed()).expect_err("a sink is refused") {
            EmitError::CudaUnsupportedOpKind { kind, .. } => {
                assert_eq!(kind, "cached_attention_sink")
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn the_two_dialects_never_share_emitted_text_for_one_op() {
        let bound = elementwise_tanh();
        let hip = emit_hip(&bound, &no_packed()).expect("hip emits");
        let cuda = Target::CUDA;
        let cuda_kernel = emit_on_target(
            cuda,
            &bound,
            &no_packed(),
            NumericPolicy::default(),
            EmitDevice::default(),
            &OperandDtypes::new(),
        )
        .expect("cuda emits");

        assert_ne!(hip.source, cuda_kernel.source);
        assert!(!hip.source.contains("cuda_"));
    }
}
