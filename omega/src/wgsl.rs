//! WGSL kernel emission — the portable counterpart of [`crate::msl::emit`],
//! one abstraction layer over: same [`BoundOp`] descriptor
//! (`proxima_tensor::bind`), same "runtime uniforms, not baked constants"
//! stance, same per-[`Keep`] execution model. [`emit_wgsl`] differs only in
//! target ISA (WGSL text instead of MSL text) and in scope — see the module
//! doc below for exactly what v1 covers and what it does not.
//!
//! # v1 scope
//!
//! - **Elementwise**: the sixteen direct [`ScalarOp`]s (`Identity`, `Add`,
//!   `Subtract`, `Multiply`, `Divide`, `Maximum`, `Minimum`, `Negate`,
//!   `Reciprocal`, `Exponential`, `Logarithm`, `SquareRoot`, `Tanh`,
//!   `Greater`, `Equal`, `Select`), plus `Erf` via the same
//!   Abramowitz & Stegun 7.1.26 polynomial `crate::msl::PROXIMA_ERF_FN` ports
//!   — see `PROXIMA_ERF_FN_WGSL`'s own doc.
//! - **`Keep::Reduce`** (matmul-shaped fold): one thread per OUTPUT element,
//!   a serial loop over the reduction dims inside the kernel — the same
//!   shape `crate::msl::push_serial_reduce_body` renders, with no SIMD-group
//!   cooperative path (WGSL subgroup operations are a device-capability
//!   extension, not baseline; see this module's own doc on why v1 stays
//!   serial).
//! - **`Keep::Scan`** (prefix fold): ONE thread, serial over every outer
//!   line and along the folded (innermost) dim within each — matching
//!   `proxima_tensor::cpu::run_scan`'s own accumulator, which persists
//!   across outer lines rather than resetting per line (see
//!   `render_scan`'s own doc). Not embarrassingly parallel the way a
//!   reduce is; v1 does not attempt a parallel prefix-sum reformulation.
//! - **`f32`, plus `f16` compute when the adapter offers it.** `Float16`
//!   renders through WGSL's `enable f16;` extension when [`WgslCaps::shader_f16`]
//!   is set (`crate::wgpu_driver::plan` sets it exactly when the acquired
//!   device requested `wgpu::Features::SHADER_F16`); otherwise it fails with
//!   [`EmitError::UnsupportedDType`], never silently falling back to `f32`
//!   compute. `BFloat16` collapses to `f32` unconditionally, the same
//!   `type_token` choice `crate::msl::type_token` makes (`bfloat` has no
//!   native WGSL type either way).
//!
//! `f16` here is COMPUTE only, not storage: every operand/output buffer
//! stays `array<f32>` (the wire format `crate::wgpu_driver`'s upload/readback
//! already speaks) — a `Float16`-dtype kernel casts `f32` down to `f16` at
//! the read and back up to `f32` at the write, so intermediate arithmetic
//! rounds the way half-precision compute does without widening the driver's
//! upload/readback byte format to native half storage the way
//! `crate::metal::upload_block`/`read_back` do. See `omega/tests/wgpu_parity.rs`
//! for the parity tolerance this rounding costs.
//!
//! # Gather (elementwise and `Keep::Reduce` only)
//!
//! An operand carrying a [`proxima_tensor::Lookup`] fetches an index out of
//! an `Indices` binding (a `storage, read` `array<f32>`, the same "an index
//! is an exact-integer float" convention `crate::msl::push_gather_fetch`
//! uses), clamps it into range, and records an out-of-range fetch into a
//! `Fault` binding (`storage, read_write` `array<atomic<u32>>`) via
//! `atomicMax` — the WGSL counterpart of `crate::msl::push_gather_fetch`'s
//! `atomic_fetch_max_explicit`. `crate::wgpu_driver` reads the fault buffer
//! back after every dispatch that gathers and turns a nonzero slot into
//! [`proxima_tensor::TensorError::GatherIndexOutOfRange`], exactly the error
//! `cpu::evaluate` reports for the same fetch. `Keep::Scan` does not take
//! this path yet (see [`EmitError::GatherNotSupported`]) — nothing in this
//! crate's v1 test surface needs a scanned gather.
//!
//! # Packed operands (elementwise and `Keep::Reduce` only)
//!
//! An operand whose bound format is `Some` (stamped from its block at bind)
//! binds as raw bytes (`array<u32>`, word-addressed — WGSL storage has no
//! byte-addressable type) instead of `array<f32>`, and every read goes
//! through the accessor [`crate::render::element`] renders for that operand
//! (`packed_element_{index}` over the module-scope `in{index}` binding, since WGSL rejects a
//! storage-address-space function parameter).
//! `crate::wgpu_driver`'s upload path uploads the codec's raw packed bytes
//! unchanged rather than dequantizing on the host. `Keep::Scan` does not take
//! this path (same boundary as gather, see [`EmitError::UnsupportedOpKind`]).
//!
//! # `Iota` and `Constant`
//!
//! Both render (position-only, `render_iota`; literal-fill,
//! `render_constant`) — the real forward fixture's RoPE positions and
//! causal mask need them, and neither takes an operand, so there is no
//! gather/packed-operand interaction to scope out.
//!
//! # Runtime uniforms, not baked constants
//!
//! Exactly [`crate::msl::emit`]'s own stance: a node's extents and strides
//! are read out of a `storage, read` `Uniforms` buffer at kernel runtime,
//! never spliced into the source text as literal numbers. Two `BoundOp`
//! nodes that agree on structure (rank, operand count, body, `Keep`) but
//! differ in concrete extents/strides/buffers emit byte-identical WGSL, the
//! same cacheability property [`crate::msl::emit`]'s own doc proves for MSL.
//!
//! `Uniforms` lives in the `storage` address space rather than `uniform`:
//! WGSL's `uniform` address space imposes std140-style 16-byte array-stride
//! padding on scalar arrays, which would force every `i32` extent/stride
//! entry to occupy 16 bytes. `storage, read` has no such requirement (natural
//! 4-byte stride for `i32`), and every consumer here only ever reads it, so
//! there is nothing `uniform`'s extra guarantees would buy.

use alloc::borrow::Cow;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::{DType, FloatLayout};
use proxima_tensor::{BoundOp, BoundOpKind, BoundOperand, ComposedBody, Keep, NodeId, ScalarOp};

use crate::backend::wgpu::dialect::Wgsl;
use crate::error::EmitError;
use crate::grid::checked_product;
use crate::identity::{op_token, reduce_epilogue_is_identity};
use crate::lowering::{
    Binding, Codec, dispatch_bindings, gather_count, gather_slots, reduction_dims,
};
use crate::render::{self, Dialect, HardwareScalar, Refusal};

/// Threads per workgroup every v1 WGSL kernel dispatches with. See
/// [`crate::sized::WORKGROUP_SIZE`] and `omega-runtime.toml`'s `[wgsl]`.
/// Folded into [`WgslKernel::entry`] would be redundant (`entry_name`
/// already keys the pipeline cache by structure) — it is instead folded
/// into the pipeline CACHE KEY `crate::wgpu_driver` builds, since two
/// kernels sharing a structural name but a different workgroup size would
/// need different compiled pipelines.
pub use crate::sized::WORKGROUP_SIZE;

/// One compiled WGSL kernel: source text, its `@compute` entry point, the
/// buffer-index -> data mapping a driver needs to bind before dispatch (the
/// same [`Binding`] list [`crate::msl::emit`] returns — no gather/fault
/// variant is ever constructed here, see the module doc), and how many
/// threads this dispatch needs (a driver divides by [`WORKGROUP_SIZE`] and
/// rounds up for the workgroup count it actually dispatches).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgslKernel {
    pub source: String,
    pub entry: String,
    pub bindings: Vec<Binding>,
    pub threads: u64,
    /// Threads per workgroup this dispatch actually needs — [`WORKGROUP_SIZE`]
    /// for every non-cooperative kernel, or the adapter's own subgroup width
    /// for a cooperative reduce (see [`WgslCaps::subgroup_size`]'s own doc):
    /// that kernel's `@compute @workgroup_size` is baked to exactly this
    /// value so one dispatched workgroup is exactly one subgroup, the same
    /// alignment `crate::msl::GridSpec::threadgroup_width` enforces for its
    /// own SIMD-group cooperative path.
    pub workgroup_size: u32,
}

/// Device capabilities [`emit_wgsl`] renders against — the WGSL counterpart
/// of what an adapter's `wgpu::Features` bitset already told
/// `crate::wgpu_driver::plan` at device-acquisition time. A capability the
/// device lacks is a NAMED rejection ([`EmitError::UnsupportedDType`]),
/// never a silent fallback to a lower-precision or serial path — see the
/// module doc's "f16 compute" section and [`crate::wgsl::WgslCaps::shader_f16`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WgslCaps {
    /// Whether the acquired `wgpu::Device` requested `wgpu::Features::SHADER_F16`
    /// — gates `DType::FLOAT16` rendering through WGSL's `enable f16;`
    /// extension. `false` (the [`Default`]) rejects every `Float16` node with
    /// [`EmitError::UnsupportedDType`], the same posture v1 already took
    /// before this capability existed.
    pub shader_f16: bool,
    /// `Some(width)` when the acquired device requested `wgpu::Features::SUBGROUP`
    /// AND the adapter reports a FIXED subgroup width (`subgroup_min_size ==
    /// subgroup_max_size` — heterogeneous adapters report a range, which
    /// this module cannot pin a `@workgroup_size` to at emit time). Gates
    /// `reduce_is_cooperative`: `None` (the [`Default`]) keeps every
    /// `Keep::Reduce` fold on the portable one-thread-per-output serial
    /// path — never a silent guess at a width the device did not confirm.
    pub subgroup_size: Option<u32>,
    /// Correctness diagnostic: disable subgroup reassociation and use the
    /// one-thread serial reduction renderer even when a fixed subgroup exists.
    /// This is default-off and is selected by the WGPU driver from
    /// `PROXIMA_WGPU_SERIAL_REDUCE`.
    pub force_serial_reductions: bool,
}

/// Emits a WGSL kernel from a bound [`BoundOp`] — see the module doc for
/// exactly which op shapes this covers in v1.
///
/// # Errors
/// [`EmitError::UnsupportedDType`] for anything but `Float32` (or `Float16`
/// when `caps.shader_f16`), [`EmitError::GatherNotSupported`] for a gathered
/// operand, [`EmitError::UnsupportedOpKind`] for `Keep::Scan` over a packed operand,
/// [`EmitError::ArityMismatch`]/[`EmitError::ReductionBodyIsSelect`]/
/// [`EmitError::EmptyScan`] for the same structural failures
/// [`crate::msl::emit`] rejects.
///
/// The reduce schedule is read from [`BoundOp::reduce_folds_as_tree`], which
/// [`crate::lowering::lower`] wrote from the numeric policy and the device's
/// [`crate::wgpu_driver::executes_for_caps`]; run `lower` on `resolved` first.
///
/// An elementwise operand of another dtype than the op's own needs no table here: every operand
/// buffer is `array<f32>` whatever its producer computed in, so `read_cast` converts it to the
/// op's scalar on read (the shared [`crate::lowering::OperandDtypes`] table would only ever say
/// `f32`).
pub fn emit_wgsl(resolved: &BoundOp, caps: WgslCaps) -> Result<WgslKernel, EmitError> {
    validate(resolved)?;
    let entry = entry_name(resolved);
    let element_type = type_token(resolved.node, resolved.dtype, &dialect_of(caps))?;
    let element_type = element_type.as_ref();
    let quantized = resolved.operand_formats().collect::<Vec<_>>();
    // `reduce_is_cooperative` is true only when `caps.subgroup_size` is
    // `Some`, but re-deriving that rather than `.expect()`-ing it keeps this
    // call site panic-free.
    let cooperative_width = if reduce_is_cooperative(resolved) {
        caps.subgroup_size
    } else {
        None
    };
    let source = match &resolved.kind {
        BoundOpKind::Elementwise { .. } => {
            render_elementwise(resolved, &entry, element_type, &quantized)?
        }
        BoundOpKind::Reduce {
            keep: Keep::Reduce, ..
        } => match cooperative_width {
            Some(width) => {
                render_reduce_cooperative(resolved, &entry, element_type, &quantized, width)?
            }
            None => render_reduce(resolved, &entry, element_type, &quantized)?,
        },
        BoundOpKind::Reduce {
            keep: Keep::Scan, ..
        } => render_scan(resolved, &entry, element_type)?,
        BoundOpKind::Iota => render_iota(resolved, &entry)?,
        BoundOpKind::Constant { value } => render_constant(resolved, &entry, *value)?,
        BoundOpKind::CachedAttention { .. } => {
            return Err(EmitError::UnsupportedOpKind {
                node: resolved.node,
                kind: "cached_attention",
            });
        }
        BoundOpKind::GatedDeltaNet { .. } => {
            return Err(EmitError::UnsupportedOpKind {
                node: resolved.node,
                kind: "gated_delta_net",
            });
        }
        BoundOpKind::MoeTopK { .. } => {
            return Err(EmitError::UnsupportedOpKind {
                node: resolved.node,
                kind: "moe_topk",
            });
        }
        BoundOpKind::TopFractionSelect { .. } => {
            return Err(EmitError::UnsupportedOpKind {
                node: resolved.node,
                kind: "top_fraction_select",
            });
        }
        BoundOpKind::RoundBatchedReduce { .. } => {
            return Err(EmitError::UnsupportedOpKind {
                node: resolved.node,
                kind: "round_batched_reduce",
            });
        }
        BoundOpKind::CachedSoftmaxWeights { .. } => {
            return Err(EmitError::UnsupportedOpKind {
                node: resolved.node,
                kind: "cached_softmax_weights",
            });
        }
        BoundOpKind::BlockQuantize { .. } => {
            return Err(EmitError::UnsupportedOpKind {
                node: resolved.node,
                kind: "block_quantize",
            });
        }
        BoundOpKind::ElementwiseTwin { .. } => {
            return Err(EmitError::UnsupportedOpKind {
                node: resolved.node,
                kind: "elementwise_twin",
            });
        }
    };
    let (threads, workgroup_size) = match cooperative_width {
        Some(width) => (
            checked_product(resolved.node, [grid_threads(resolved)?, u64::from(width)])?,
            width,
        ),
        None => (grid_threads(resolved)?, WORKGROUP_SIZE),
    };
    // the last workgroup is padded to a whole number of threads and every one of
    // them computes `gid` as an i32 before the `gid >= total` guard, so it is the
    // padded count that must fit, not the requested one
    if threads.next_multiple_of(u64::from(workgroup_size)) > MAX_GRID_THREADS {
        return Err(EmitError::GridExceedsThreadIndex {
            node: resolved.node,
            threads,
            limit: MAX_GRID_THREADS,
        });
    }
    Ok(WgslKernel {
        source,
        entry,
        bindings: dispatch_bindings(resolved),
        threads,
        workgroup_size,
    })
}

/// Whether `resolved` takes the SIMD-group-cooperative reduce path instead
/// of the one-thread-per-output serial fold — the WGSL counterpart of
/// `crate::msl::reduce_is_cooperative_dispatch`: a `Keep::Reduce` fold, associative
/// reduce op, policy and device width all decided by `lower`
/// ([`BoundOp::reduce_folds_as_tree`]); the two gates left here are limits of
/// what this renderer can spell: no broadcast epilogue, and no gathered operand (a
/// cooperative lane striding through the reduction would need its own
/// fault-slot contribution, which this pass does not implement).
fn reduce_is_cooperative(resolved: &BoundOp) -> bool {
    match &resolved.kind {
        BoundOpKind::Reduce {
            keep: Keep::Reduce,
            epilogue_broadcast_axes,
            ..
        } => {
            resolved.reduce_folds_as_tree
                && epilogue_broadcast_axes.is_empty()
                && gather_count(resolved) == 0
        }
        _ => false,
    }
}

/// The WGSL subgroup builtin that combines one lane's private accumulator
/// across the whole subgroup — the counterpart of `crate::msl::simd_combine_fn`.
/// Add is emitted as an explicit shuffle tree in `render_reduce_cooperative`
/// so its floating-point order matches the CUDA lowering; only the remaining
/// associative operations use their native subgroup combiner here.
fn subgroup_combine_fn(node: NodeId, op: ScalarOp) -> Result<&'static str, EmitError> {
    match op {
        ScalarOp::Add => Err(EmitError::NonCooperativeReduceOp {
            node,
            op: op_token(op),
        }),
        ScalarOp::Multiply => Ok("subgroupMul"),
        ScalarOp::Maximum => Ok("subgroupMax"),
        ScalarOp::Minimum => Ok("subgroupMin"),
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

/// The algebraic identity `op` folds against without changing a value — the
/// WGSL counterpart of `crate::msl::cooperative_identity_token`. Every lane
/// but lane 0 seeds its private accumulator with this (never the `BoundOp`'s
/// own `ReduceInit`, which may be `FirstElement` or otherwise mismatched
/// with `op`), so folding it into the final subgroup combine can never
/// perturb the result.
fn cooperative_identity_token(node: NodeId, op: ScalarOp) -> Result<&'static str, EmitError> {
    match op {
        ScalarOp::Add => Ok("0.0"),
        ScalarOp::Multiply => Ok("1.0"),
        ScalarOp::Maximum => Ok("bitcast<f32>(0xff800000u)"),
        ScalarOp::Minimum => Ok("bitcast<f32>(0x7f800000u)"),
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

/// The dialect of an adapter with `caps`: the one place the narrow-float capability is read.
fn dialect_of(caps: WgslCaps) -> Wgsl {
    Wgsl::with_narrow_float(caps.shader_f16)
}

/// The spelling of the row the layout's fields equal when `dialect` spells it, an error when only
/// the narrow-float extension would, and `f32` for every other layout (buffers speak
/// `array<f32>`; the layout codec narrows at the host boundary).
fn type_token(node: NodeId, dtype: DType, dialect: &Wgsl) -> Result<Cow<'static, str>, EmitError> {
    match dtype {
        DType::Layout(layout) if layout.width() <= 32 => {
            let row = HardwareScalar::of(&Wgsl::with_narrow_float(true), &layout);
            match row {
                Some(row) => dialect.scalar(row).ok_or(EmitError::UnsupportedDType {
                    node,
                    dtype,
                    backend: "wgsl",
                }),
                None => Ok(Cow::Borrowed("f32")),
            }
        }
        DType::Layout(_) => Err(EmitError::UnsupportedDType {
            node,
            dtype,
            backend: "wgsl",
        }),
        other => Err(EmitError::UnsupportedDType {
            node,
            dtype: other,
            backend: "wgsl",
        }),
    }
}

/// The hardware facts of an adapter with `caps`: the rows its dialect spells, the same dialect
/// value [`type_token`] renders from.
pub(crate) fn hardware_facts_for(caps: WgslCaps) -> (u32, Option<FloatLayout>) {
    render::hardware_facts(&dialect_of(caps))
}

/// Whether operand reads/output writes for `element_type` need a cast — true
/// for every element type but `f32`, since [`crate::wgpu_driver`]'s
/// operand/output buffers always speak `array<f32>` (see the module doc's
/// "f16 here is COMPUTE only" note).
fn needs_f32_cast(element_type: &str) -> bool {
    element_type != "f32"
}

fn read_cast(element_type: &str, expr: &str) -> String {
    if needs_f32_cast(element_type) {
        format!("{element_type}({expr})")
    } else {
        expr.to_string()
    }
}

fn write_cast(element_type: &str, expr: &str) -> String {
    if needs_f32_cast(element_type) {
        format!("f32({expr})")
    } else {
        expr.to_string()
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
        // `render_reduce`/`render_reduce_cooperative` (this module's
        // `Keep::Reduce` renderers) now fold `BoundOpKind::Reduce::
        // epilogue_body` into their output write via
        // `push_reduce_epilogue_write`, mirroring `crate::msl`'s own. Scan's
        // renderer (`render_scan`) has no such write hook yet -- same "no
        // renderer, reject" contract, scoped to the one shape still missing
        // it.
        if *keep == Keep::Scan && !reduce_epilogue_is_identity(epilogue_body, epilogue_operands) {
            return Err(EmitError::UnsupportedOpKind {
                node: resolved.node,
                kind: "scan with a fused epilogue",
            });
        }
        if *keep == Keep::Scan {
            if resolved.extents.is_empty() {
                return Err(EmitError::EmptyScan {
                    node: resolved.node,
                });
            }
            // scan's accumulator persists across every outer line (see
            // `render_scan`'s own doc) -- gather and packed-operand support
            // there both need their own running-offset tracking
            // `crate::msl::render_scan` carries and this module's v1 has not
            // ported yet, see the module doc.
            for (_, _, gather, format) in resolved.operands() {
                if gather.is_some() {
                    return Err(EmitError::GatherNotSupported {
                        node: resolved.node,
                    });
                }
                if format.is_some() {
                    return Err(EmitError::UnsupportedOpKind {
                        node: resolved.node,
                        kind: "scan over a packed operand",
                    });
                }
            }
        }
    }
    Ok(())
}

/// Widest grid a `wgsl` kernel indexes: its `gid` is `i32` and WGSL has no
/// 64-bit integer to widen it into, so unlike `msl` and `cuda` there is no
/// wider form to fall back to -- a bigger grid is rejected at emit time.
const MAX_GRID_THREADS: u64 = i32::MAX as u64;

fn grid_threads(resolved: &BoundOp) -> Result<u64, EmitError> {
    let extents_product = || checked_product(resolved.node, resolved.extents.iter().copied());
    match &resolved.kind {
        BoundOpKind::Elementwise { .. } => extents_product(),
        BoundOpKind::Reduce {
            keep: Keep::Reduce,
            output_axes,
            epilogue_broadcast_axes,
            ..
        } => {
            if epilogue_broadcast_axes.is_empty() {
                checked_product(
                    resolved.node,
                    output_axes
                        .iter()
                        .map(|dim| resolved.extents[*dim as usize]),
                )
            } else {
                extents_product()
            }
        }
        // exactly one thread -- see `render_scan`'s own doc on why a scan's
        // accumulator persists across every outer line rather than resetting
        // per line, which rules out one thread per line.
        BoundOpKind::Reduce {
            keep: Keep::Scan, ..
        } => Ok(1),
        // `CachedAttention`/`GatedDeltaNet`/`RoundBatchedReduce`/
        // `CachedSoftmaxWeights` never reach this function in practice --
        // `emit_wgsl`'s own kind-match returns `EmitError::UnsupportedOpKind`
        // for each before `grid_threads` is called. Grouped with
        // `Iota`/`Constant` only to satisfy exhaustiveness with a harmless
        // value, never a real dispatch shape.
        BoundOpKind::Iota
        | BoundOpKind::Constant { .. }
        | BoundOpKind::CachedAttention { .. }
        | BoundOpKind::GatedDeltaNet { .. }
        | BoundOpKind::MoeTopK { .. }
        | BoundOpKind::TopFractionSelect { .. }
        | BoundOpKind::RoundBatchedReduce { .. }
        | BoundOpKind::CachedSoftmaxWeights { .. }
        | BoundOpKind::BlockQuantize { .. }
        | BoundOpKind::ElementwiseTwin { .. } => extents_product(),
    }
}

/// This language's own [`crate::identity::kernel_identity`] — see that
/// module's doc for the full union of axes folded in and why. Unlike
/// `crate::msl::entry_name` (frozen: byte-identical to what it always
/// produced, since it is embedded literally in emitted MSL source and
/// `crate::msl::kernel_cache_key` is the identity that is free to change),
/// WGSL conflates "embedded kernel name" and "pipeline cache identity" into
/// this ONE string (`crate::wgpu_driver::pipeline_for` keys on it directly),
/// so this function IS both, and gains every axis the shared identity now
/// covers that it did not before: dtype width class and per-operand packed
/// codec — this census's own finding, `crate::wgsl`'s `packed_element_fn`
/// renders a different body per codec but this name never said so.
fn entry_name(resolved: &BoundOp) -> String {
    crate::identity::kernel_identity(
        crate::identity::KernelLanguage::Wgsl,
        resolved,
        crate::identity::MetalOnlyExtras::default(),
        // Wgpu has no `BoundOpKind::CachedAttention` renderer either (same
        // `fuse_cached_attention: false` call in `wgpu_driver.rs`), so a
        // policy value never actually varies this identity string.
        proxima_numeric::NumericPolicy::default(),
    )
}

/// `metal_stdlib` has no `erf`; WGSL's own standard library has none either
/// (no `erf` in any WGSL builtin function list). Same Abramowitz & Stegun
/// 7.1.26 approximation `crate::msl::PROXIMA_ERF_FN` ports, restated in WGSL
/// syntax (`fma` is a WGSL builtin over `f32`/vectors, so the polynomial
/// itself is unchanged) so a WGSL kernel and the CPU/Metal paths it is
/// checked against all run the identical formula.
const PROXIMA_ERF_FN_WGSL: &str = "\
fn proxima_erf(x: f32) -> f32 {
    let sign: f32 = select(1.0, -1.0, x < 0.0);
    let magnitude: f32 = abs(x);
    let t: f32 = 1.0 / fma(0.3275911, magnitude, 1.0);
    let poly: f32 = t * fma(fma(fma(fma(1.061405429, t, -1.453152027), t, 1.421413741), t, -0.284496736), t, 0.254829592);
    return sign * fma(poly, -exp(-magnitude * magnitude), 1.0);
}
";

fn scalar_op_expr(op: ScalarOp, args: &[&str]) -> String {
    match op {
        ScalarOp::Identity => (*args.first().unwrap_or(&"0.0")).into(),
        ScalarOp::Add => format!("({} + {})", args[0], args[1]),
        ScalarOp::Subtract => format!("({} - {})", args[0], args[1]),
        ScalarOp::Multiply => format!("({} * {})", args[0], args[1]),
        ScalarOp::Divide => format!("({} / {})", args[0], args[1]),
        ScalarOp::Maximum => format!("max({}, {})", args[0], args[1]),
        ScalarOp::Minimum => format!("min({}, {})", args[0], args[1]),
        ScalarOp::Negate => format!("(-{})", args[0]),
        ScalarOp::Reciprocal => format!("(1.0 / {})", args[0]),
        ScalarOp::Exponential => format!("exp({})", args[0]),
        ScalarOp::Logarithm => format!("log({})", args[0]),
        ScalarOp::SquareRoot => format!("sqrt({})", args[0]),
        ScalarOp::Tanh => format!("tanh({})", args[0]),
        ScalarOp::Erf => format!("proxima_erf({})", args[0]),
        ScalarOp::Greater => format!("select(0.0, 1.0, {} > {})", args[0], args[1]),
        ScalarOp::Equal => format!("select(0.0, 1.0, abs({} - {}) == 0.0)", args[0], args[1]),
        ScalarOp::Select => format!("select({}, {}, {} != 0.0)", args[2], args[1], args[0]),
    }
}

/// `(init expression, seeded-from-the-start)` — the WGSL counterpart of
/// `crate::msl::fold_init_tokens`. `NegativeInfinity`/`PositiveInfinity` are
/// bitcast rather than a literal keyword: WGSL's base spec has no portable
/// `INFINITY` token, and `1.0 / 0.0` is not guaranteed IEEE-754 semantics at
/// WGSL const-eval time, so the exact bit pattern is spelled directly.
fn fold_init_tokens(init: proxima_tensor::ReduceInit) -> (&'static str, &'static str) {
    use proxima_tensor::ReduceInit;
    match init {
        ReduceInit::Zero => ("0.0", "true"),
        ReduceInit::One => ("1.0", "true"),
        ReduceInit::NegativeInfinity => ("bitcast<f32>(0xff800000u)", "true"),
        ReduceInit::PositiveInfinity => ("bitcast<f32>(0x7f800000u)", "true"),
        ReduceInit::FirstElement => ("0.0", "false"),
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
            source.push_str(&format!(
                "{indent}let step{index}: {element_type} = {expr};\n"
            ));
        },
    )
}

/// [`push_body_steps`]'s counterpart for [`BoundOpKind::Reduce::
/// epilogue_body`] — the WGSL sibling of `crate::msl::
/// push_epilogue_body_steps`, reading `epi_scratch[i]`/`epi_step{k}` instead
/// of `push_body_steps`'s `scratch[i]`/`step{k}` so the epilogue's own
/// operand table never collides with the fold's.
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
                "{indent}let epi_step{index}: {element_type} = {expr};\n"
            ));
        },
    )
}

/// Shared write tail for every wgsl reduce renderer that folds an output
/// element ([`render_reduce`], [`render_reduce_cooperative`]) — the WGSL
/// counterpart of `crate::msl::push_reduce_epilogue_write`. `coord` gives the
/// OUTPUT-axis-order coordinate expression for axis `dim`. When the epilogue
/// is the untouched identity default ([`reduce_epilogue_is_identity`]), this
/// emits exactly the one-line `out[...] = accumulator;` write every caller
/// emitted before epilogue fusion existed, cast the same way
/// [`write_cast`] always has.
#[allow(clippy::too_many_arguments)]
fn push_reduce_epilogue_write(
    source: &mut String,
    epilogue_body: &ComposedBody,
    epilogue_operands: &[BoundOperand],
    output_rank: usize,
    element_type: &str,
    indent: &str,
    coord: impl Fn(usize) -> String,
    accumulator_expr: &str,
    out_offset_expr: &str,
) {
    if reduce_epilogue_is_identity(epilogue_body, epilogue_operands) {
        let stored = write_cast(element_type, accumulator_expr);
        source.push_str(&format!("{indent}out[{out_offset_expr}] = {stored};\n"));
        return;
    }
    let epilogue_operand_count = epilogue_operands.len();
    source.push_str(&format!(
        "{indent}var epi_scratch: array<{element_type}, {}>;\n",
        epilogue_operand_count + 1
    ));
    for index in 0..epilogue_operand_count {
        source.push_str(&format!(
            "{indent}var epi_off{index}: i32 = u.epilogue_operand_base[{index}];\n"
        ));
        for dim in 0..output_rank {
            source.push_str(&format!(
                "{indent}epi_off{index} += {} * u.epilogue_operand_strides[{index}][{dim}];\n",
                coord(dim)
            ));
        }
        let read = read_cast(element_type, &format!("epi{index}[epi_off{index}]"));
        source.push_str(&format!("{indent}epi_scratch[{index}] = {read};\n"));
    }
    source.push_str(&format!(
        "{indent}epi_scratch[{epilogue_operand_count}] = {accumulator_expr};\n"
    ));
    let epi_value = push_epilogue_body_steps(source, epilogue_body, indent, element_type);
    let stored = write_cast(element_type, &epi_value);
    source.push_str(&format!("{indent}out[{out_offset_expr}] = {stored};\n"));
}

fn preamble(
    source: &mut String,
    operand_count: usize,
    epilogue_operand_count: usize,
    gather_count: usize,
    quantized: &[Option<Codec>],
    element_type: &str,
    uniforms_struct: &str,
) -> Result<(), EmitError> {
    // `enable` directives are WGSL module-scope items that MUST precede
    // every other declaration -- see the module doc's "f16 compute" section.
    if element_type == "f16" {
        source.push_str("enable f16;\n");
    }
    source.push_str(PROXIMA_ERF_FN_WGSL);
    source.push('\n');
    push_packed_accessors(source, quantized)?;
    source.push_str(uniforms_struct);
    source.push('\n');
    let wide = HardwareScalar::widest(&Wgsl::default()).ok_or(EmitError::WgslLayoutRefused {
        refusal: Refusal::NoWideScalar,
    })?;
    let word = Wgsl::default()
        .unsigned(wide.bytes())
        .ok_or(EmitError::WgslLayoutRefused {
            refusal: Refusal::NoIntegerOfWidth {
                bytes: wide.bytes(),
            },
        })?;
    let dense = Wgsl::default()
        .scalar(wide)
        .ok_or(EmitError::WgslLayoutRefused {
            refusal: Refusal::NoWideScalar,
        })?;
    for index in 0..operand_count {
        // a packed operand buffer is raw bytes reinterpreted as words; the dialect byte_at splits them
        let element = if quantized.get(index).copied().flatten().is_some() {
            &word
        } else {
            &dense
        };
        let binding_type = format!("array<{element}>");
        source.push_str(&format!(
            "@group(0) @binding({index}) var<storage, read> in{index}: {binding_type};\n"
        ));
    }
    // A [`proxima_tensor::BoundOpKind::Reduce::epilogue_operands`] entry is
    // always a plain, un-gathered, un-packed `f32` buffer -- the same
    // restriction `crate::msl::kernel_signature`'s own `epi{index}` params
    // carry -- so each gets one flat storage buffer, positioned right after
    // the fold's own operands and before anything gather adds (mirrors
    // `all_read_sources`'s operand-then-epilogue order, which is what
    // `bindings` below walks).
    for index in 0..epilogue_operand_count {
        source.push_str(&format!(
            "@group(0) @binding({}) var<storage, read> epi{index}: array<f32>;\n",
            operand_count + index
        ));
    }
    for slot in 0..gather_count {
        source.push_str(&format!(
            "@group(0) @binding({}) var<storage, read> gather_idx{slot}: array<f32>;\n",
            operand_count + epilogue_operand_count + slot
        ));
    }
    let output_binding = operand_count + epilogue_operand_count + gather_count;
    source.push_str(&format!(
        "@group(0) @binding({output_binding}) var<storage, read_write> out: array<f32>;\n"
    ));
    let uniforms_binding = output_binding + 1;
    source.push_str(&format!(
        "@group(0) @binding({uniforms_binding}) var<storage, read> u: Uniforms;\n"
    ));
    if gather_count > 0 {
        let fault_binding = uniforms_binding + 1;
        source.push_str(&format!(
            "@group(0) @binding({fault_binding}) var<storage, read_write> fault: array<atomic<u32>>;\n"
        ));
    }
    source.push('\n');
    Ok(())
}

/// One accessor per packed operand, rendered by the shared [`crate::render::element`] over the
/// operand's module-scope `in{index}` binding (WGSL cannot pass a storage pointer to a function, so
/// the buffer is named, not a parameter). [`wgsl_operand_read`] calls it through [`crate::render::read`].
fn push_packed_accessors(
    source: &mut String,
    quantized: &[Option<Codec>],
) -> Result<(), EmitError> {
    let dialect = Wgsl::default();
    let wide = HardwareScalar::widest(&dialect).ok_or(EmitError::WgslLayoutRefused {
        refusal: Refusal::NoWideScalar,
    })?;
    for (index, format) in quantized.iter().enumerate() {
        let Some(format) = format else { continue };
        let accessor = render::element(
            &dialect,
            wide,
            format,
            &format!("in{index}"),
            &format!("packed_element_{index}"),
        )
        .map_err(|refusal| EmitError::WgslLayoutRefused { refusal })?;
        source.push_str(&accessor);
        source.push('\n');
    }
    Ok(())
}

/// Declares the `Uniforms` fields `push_packed_physical_offset`'s runtime
/// conversion needs — one `i32` pair per operand, filled per dispatch by
/// `crate::wgpu_driver::pack_reduce_uniforms`/`pack_elementwise_uniforms`
/// via `packed_row_shape`. Declared only when at least one operand is
/// packed (`entry_name`'s own kernel identity already varies on that, via
/// the operand formats (`BoundOp::operand_formats`) — see why two operands
/// differing only in codec cannot share a compiled kernel), so a
/// packed-free kernel's `Uniforms` struct, and its shared pipeline-cache
/// identity, are byte-for-byte what they were before this fix.
fn push_packed_row_uniform_fields(
    source: &mut String,
    operand_count: usize,
    quantized: &[Option<Codec>],
) {
    if !quantized.iter().any(Option::is_some) {
        return;
    }
    source.push_str(&format!(
        "    packed_row_count: array<i32, {operand_count}>,\n"
    ));
    source.push_str(&format!(
        "    packed_contraction_width: array<i32, {operand_count}>,\n"
    ));
}

/// Declares the `Uniforms` fields a gather needs — the WGSL counterpart of
/// `crate::msl::push_gather_uniform_fields`. Declared only when
/// `gather_count > 0`, so a gather-free kernel's `Uniforms` struct is
/// byte-for-byte what it was before gather existed.
fn push_gather_uniform_fields(source: &mut String, gather_count: usize, rank_len: usize) {
    if gather_count == 0 {
        return;
    }
    source.push_str(&format!(
        "    gather_index_base: array<i32, {gather_count}>,\n"
    ));
    source.push_str(&format!(
        "    gather_index_strides: array<array<i32, {rank_len}>, {gather_count}>,\n"
    ));
    source.push_str(&format!(
        "    gather_element_stride: array<i32, {gather_count}>,\n"
    ));
    source.push_str(&format!("    gather_extent: array<i32, {gather_count}>,\n"));
}

/// Records an out-of-range fetched index into `fault[gather_slot]` — the
/// WGSL counterpart of `crate::msl::push_gather_fault_check`. `atomicMax`
/// plays the same role `atomic_fetch_max_explicit` does on the Metal side:
/// whichever value wins under concurrent invocations is still a genuine
/// fault, and the driver only needs to know one occurred and at what value.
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
        "{indent}    atomicMax(&fault[{gather_slot}], u32(max(fetched{operand_index}, 0)) + 1u);\n"
    ));
    source.push_str(&format!("{indent}}}\n"));
}

/// Emits the fetch for one gathered operand — the WGSL counterpart of
/// `crate::msl::push_gather_fetch`: reads the index, checks and records a
/// fault, clamps into range regardless (so the read this drives always
/// lands in bounds), and adds the resulting offset into `offset_var`.
fn push_gather_fetch(
    source: &mut String,
    operand_index: usize,
    gather_slot: usize,
    rank: usize,
    coord_var: &str,
    offset_var: &str,
) {
    source.push_str(&format!(
        "    var gather_off{operand_index}: i32 = u.gather_index_base[{gather_slot}];\n"
    ));
    for dim in 0..rank {
        source.push_str(&format!(
            "    gather_off{operand_index} += {coord_var}[{dim}] * u.gather_index_strides[{gather_slot}][{dim}];\n"
        ));
    }
    source.push_str(&format!(
        "    var fetched{operand_index}: i32 = i32(gather_idx{gather_slot}[gather_off{operand_index}]);\n"
    ));
    push_gather_fault_check(source, operand_index, gather_slot, "    ");
    source.push_str(&format!(
        "    fetched{operand_index} = max(0, min(fetched{operand_index}, u.gather_extent[{gather_slot}] - 1));\n"
    ));
    source.push_str(&format!(
        "    {offset_var} += fetched{operand_index} * u.gather_element_stride[{gather_slot}];\n"
    ));
}

/// `gid` reconstructs the flat thread index from `workgroup_id`/
/// `num_workgroups` rather than reading `global_invocation_id.x` directly --
/// `global_invocation_id.x` alone only tells the truth for a `(N, 1, 1)`
/// dispatch, and `crate::wgpu_driver::dispatch_grid` folds a `workgroups`
/// count exceeding the device's `max_compute_workgroups_per_dimension` into
/// an `(x, y)` grid instead (a real vocab-sized reduce, with an
/// `output_axes` product past 65535, hits this on this GPU).
/// `workgroup_id.y * num_workgroups.x + workgroup_id.x` is the flat
/// workgroup index across THAT grid, identical to plain `workgroup_id.x`
/// whenever `num_workgroups.y == 1` (every dispatch this driver issued
/// before `dispatch_grid` existed), so this is the same value for every
/// kernel that never needed the split, and the right one for every kernel
/// that does -- change this without also changing `crate::wgpu_driver`'s
/// dispatch call and a kernel silently reads/writes the wrong element
/// instead of erroring.
fn kernel_signature(source: &mut String, entry: &str) {
    source.push_str(&format!("@compute @workgroup_size({WORKGROUP_SIZE})\n"));
    source.push_str(&format!(
        "fn {entry}(@builtin(global_invocation_id) global_id: vec3<u32>, \
         @builtin(num_workgroups) num_workgroups: vec3<u32>) {{\n"
    ));
    source.push_str(&format!(
        "    let gid: i32 = i32(global_id.x + global_id.y * num_workgroups.x * {WORKGROUP_SIZE}u);\n"
    ));
}

/// [`kernel_signature`]'s cooperative-reduce counterpart: dispatched at
/// exactly `width` threads per workgroup (baked into `@workgroup_size` so
/// one workgroup is exactly one subgroup) and carries the extra
/// `subgroup_invocation_id` builtin every lane needs to know its own
/// position within that subgroup. `gid` is reconstructed from
/// `workgroup_id`/`num_workgroups` for the same reason [`kernel_signature`]'s
/// own doc gives -- `render_reduce_cooperative` divides this by `width` to
/// recover the output-row index, and one workgroup is exactly one output
/// row here, so `gid / width` must still equal the flat workgroup index
/// after a 2D dispatch split, not just `workgroup_id.x` alone.
fn cooperative_kernel_signature(source: &mut String, entry: &str, width: u32) {
    source.push_str(&format!("@compute @workgroup_size({width})\n"));
    source.push_str(&format!(
        "fn {entry}(@builtin(global_invocation_id) global_id: vec3<u32>, \
         @builtin(num_workgroups) num_workgroups: vec3<u32>, \
         @builtin(subgroup_invocation_id) lane: u32) {{\n"
    ));
    source.push_str(&format!(
        "    let gid: i32 = i32(global_id.x + global_id.y * num_workgroups.x * {width}u);\n"
    ));
}

/// A packed weight operand's own logical shape CAN be declared with its
/// contraction axis (or axes — `wo`'s own `"ugdo->sugdo"` contracts THREE,
/// `u`,`g`,`d`, at once) declared FIRST (`spec.rs`'s `"ihd->shdi"`-style GQA
/// projections declare `wq` as `[embedding, heads, head_dim]`; `wo` as
/// `[u, g, d, embedding_out]`), in which case the canonical row-major
/// strides `operand_strides` carries for it address a `[contraction...,
/// row]`-ordered space — but the physical GGUF bytes pack the opposite way
/// round: `row_count` whole rows back to back, each `contraction_width`
/// contiguous elements wide (`run_reduce_quantized`'s own doc,
/// `proxima-tensor/src/cpu.rs`: "the physical weight row a given (h, d)
/// pair needs is h * head_dim + d, exactly GGUF's own on-disk row order").
/// A weight declared with its contraction axis LAST (the ordinary
/// convention every other packed matmul this crate renders uses) has NO
/// such mismatch — canonical stride already puts it at 1, matching physical
/// order exactly. Picking "whichever axis has the largest stride" cannot
/// tell these two conventions apart GLOBALLY (confirmed the hard way: an
/// earlier version of this fix did exactly that across every axis and
/// broke every ordinary contraction-last packed matmul parity test) —
/// `contraction_axes` must come from the CALLER, which knows exactly which
/// axes are actually being contracted (the reduce's own reduction axes, or
/// the axes a plain elementwise product's OTHER operand also varies on),
/// never guessed from stride magnitude alone globally. WITHIN that known
/// set, though, canonical row-major composition guarantees every
/// contraction axis's own combined stride is monotonic in declared order,
/// so the group's own outermost (largest-stride) member's stride IS the
/// true `row_count` — that narrower, axis-scoped use of "largest stride"
/// is sound precisely because the set was already proven correct by the
/// caller, not guessed. `proxima-tensor::cpu`'s
/// `materialize_quantized_weight_output`/`packed_operand_row_shape` apply
/// the identical, axis-precise conversion for the CPU-side dense-buffer
/// case; this is its WGSL twin.
///
/// Returns `(1, 1)` — the pair `push_packed_physical_offset`'s own runtime
/// formula treats as an identity no-op — when `contraction_axes` is empty,
/// every listed axis has extent `<= 1`, or the group's own combined stride
/// is already `<= 1` (already physically contiguous there). Deliberately
/// returns PLAIN VALUES, never text baked into the WGSL source: two nodes
/// with the same structural `entry_name`/pipeline-cache identity (same
/// rank, dtype, codec, body shape — e.g. Q's and K's own GQA projection
/// reduces, identical in every way `entry_name` hashes except their actual
/// head counts) SHARE one compiled kernel, the same way they already share
/// one compiled kernel for different `extents` via `operand_strides`'s own
/// uniform values — baking `row_count`/`contraction_width` into the WGSL
/// TEXT instead (an earlier version of this fix did exactly that) breaks
/// the instant two such nodes disagree on the actual values, since
/// whichever compiles first silently wins the shared cache entry for both
/// (confirmed the hard way: Q came out correct, K silently reused Q's own
/// baked-in row_count on a real device). `crate::wgpu_driver::pack_reduce_
/// uniforms`/`pack_elementwise_uniforms` call this at BIND time, per node,
/// to fill the new `packed_row_count`/`packed_contraction_width` uniform
/// arrays this function's own runtime formula reads back per dispatch.
pub(crate) fn packed_row_shape(
    resolved: &BoundOp,
    operand_index: usize,
    contraction_axes: &[u16],
) -> (i64, i64) {
    let no_conversion = (1, 1);
    let Some((_, layout, _, _)) = resolved.operands().get(operand_index) else {
        return no_conversion;
    };
    if contraction_axes.is_empty() {
        return no_conversion;
    }
    let contraction_width: i64 = contraction_axes
        .iter()
        .map(|&axis| resolved.extents.get(axis as usize).copied().unwrap_or(1) as i64)
        .product();
    if contraction_width <= 1 {
        return no_conversion;
    }
    // The discriminator for "does this operand need converting AT ALL":
    // the contraction group's own INNERMOST member's stride. When it is
    // already `1`, the group already sits at the physically fast/inner
    // position (declared order already matches physical order -- the
    // ordinary contraction-last convention every OTHER packed matmul in
    // this crate uses), and nothing should be touched. Only when the
    // group's own innermost stride is NOT `1` (something else, a row/
    // output axis, occupies the fast position instead) does the mismatch
    // this whole function corrects actually exist. Dropping this check
    // when generalizing from one contraction axis to a group is exactly
    // what regressed every ordinary contraction-last packed matmul parity
    // test the hard way: `row_count` computed as `1` is not automatically
    // a safe no-op once it is reached via division rather than compared
    // directly against a stride, so the check must happen BEFORE that
    // division, not be inferred from its result.
    let min_contraction_stride = contraction_axes
        .iter()
        .map(|&axis| layout.stride(axis))
        .min()
        .unwrap_or(1);
    if min_contraction_stride <= 1 {
        return no_conversion;
    }
    // `row_count` is NOT the largest stride among `contraction_axes` --
    // that only happens to equal the true row count when there is exactly
    // one contraction axis (`wq`/`wk`'s own shape: canonical row-major
    // makes a lone leading axis's stride the product of every LATER axis,
    // which in that case is entirely the row/output group). `wo`'s own
    // three-axis group (`u`,`g`,`d`, all declared before the single output
    // axis `o`) breaks that coincidence: the group's own outermost member
    // (`u`) has stride `g_extent * d_extent * o_extent`, which double-counts
    // `g`/`d`'s own extents (confirmed the hard way: this exact formula,
    // before this fix, computed `row_count = 262144` for a real `wo` whose
    // true row count is `1024`). The general, correct derivation: every
    // axis this operand ACTUALLY varies over (nonzero stride) is either
    // part of the contraction group or part of the row/output group, with
    // no third kind — so `total_real_elements / contraction_width` is
    // exactly the row count, regardless of how many axes make up either
    // side or which side is declared first.
    let total_real_elements: i64 = (0..resolved.extents.len() as u16)
        .filter(|&axis| layout.stride(axis) != 0)
        .map(|axis| resolved.extents[axis as usize] as i64)
        .product();
    let row_count = total_real_elements / contraction_width;
    if row_count <= 1 {
        return no_conversion;
    }
    (row_count, contraction_width)
}

/// The axes a plain elementwise product's packed operand is contracted
/// along: every axis where BOTH this operand AND at least one other
/// operand vary (nonzero stride) — the shared, dotted dimensions, as
/// opposed to an axis only the packed operand varies on (its own "row"
/// split, e.g. `h`/`d`) or only another operand varies on (that operand's
/// own broadcast batch axis, e.g. `s`). Empty when no such axis exists —
/// `packed_row_shape` already treats an empty set as "nothing to convert".
pub(crate) fn packed_contraction_axes_elementwise(
    resolved: &BoundOp,
    operand_index: usize,
) -> Vec<u16> {
    let operands = resolved.operands();
    let Some((_, weight_layout, _, _)) = operands.get(operand_index) else {
        return Vec::new();
    };
    (0..resolved.extents.len() as u16)
        .filter(|&axis| {
            resolved.extents[axis as usize] > 1
                && weight_layout.stride(axis) != 0
                && operands
                    .iter()
                    .enumerate()
                    .any(|(other_index, (_, other_layout, _, _))| {
                        other_index != operand_index && other_layout.stride(axis) != 0
                    })
        })
        .collect()
}

/// Emits the runtime physical-offset conversion every packed-operand read
/// at operand `index` must use instead of the caller's own canonical
/// `off{index}` — `packed_row_shape`'s own formula, but reading
/// `u.packed_row_count[index]`/`u.packed_contraction_width[index]` from the
/// UNIFORM buffer (filled per dispatch by `crate::wgpu_driver::pack_reduce_
/// uniforms`/`pack_elementwise_uniforms`) rather than baking either value
/// into the WGSL text — see `packed_row_shape`'s own doc for why: this
/// keeps the emitted SOURCE identical (and therefore safely shareable
/// across the pipeline cache) for every node with the same structural
/// shape, regardless of their differing actual head counts. `(1, 1)` is
/// the identity pair (`off % 1 == 0`, `off / 1 == off`), so this formula is
/// unconditionally safe to emit for every packed operand, including one
/// `packed_row_shape` found nothing to convert for.
fn push_packed_physical_offset(source: &mut String, indent: &str, index: usize) -> String {
    source.push_str(&format!(
        "{indent}let off{index}_physical: i32 = (off{index} % u.packed_row_count[{index}]) * u.packed_contraction_width[{index}] + off{index} / u.packed_row_count[{index}];\n"
    ));
    format!("off{index}_physical")
}

/// How operand `index` is READ, given the element-offset expression the
/// caller already computed — the WGSL counterpart of `crate::msl::operand_read`.
/// A plain operand is a direct index; a packed operand's element offset
/// splits into a super-block (`offset / block_elements`, scaled to a byte
/// offset by `block_bytes`) and a position inside it (`offset % block_elements`);
/// [`crate::render::read`] writes that split for the accessor [`push_packed_accessors`] rendered.
fn wgsl_operand_read(index: usize, offset_expr: &str, codec: Option<Codec>) -> String {
    match codec {
        None => format!("in{index}[{offset_expr}]"),
        Some(codec) => render::read(
            &Wgsl::default(),
            &codec,
            &format!("in{index}"),
            &format!("u32({offset_expr})"),
            &format!("packed_element_{index}"),
        ),
    }
}

fn render_elementwise(
    resolved: &BoundOp,
    entry: &str,
    element_type: &str,
    quantized: &[Option<Codec>],
) -> Result<String, EmitError> {
    let rank = resolved.extents.len();
    let rank_len = rank.max(1);
    let operand_count = resolved.operands().len();
    let gather_total = gather_count(resolved);
    let slots = gather_slots(resolved);

    let mut uniforms = String::new();
    uniforms.push_str("struct Uniforms {\n");
    uniforms.push_str("    total_elements: i32,\n");
    uniforms.push_str(&format!("    extents: array<i32, {rank_len}>,\n"));
    uniforms.push_str(&format!("    operand_base: array<i32, {operand_count}>,\n"));
    uniforms.push_str(&format!(
        "    operand_strides: array<array<i32, {rank_len}>, {operand_count}>,\n"
    ));
    push_packed_row_uniform_fields(&mut uniforms, operand_count, quantized);
    push_gather_uniform_fields(&mut uniforms, gather_total, rank_len);
    uniforms.push_str("};\n");

    let mut source = String::new();
    preamble(
        &mut source,
        operand_count,
        0,
        gather_total,
        quantized,
        element_type,
        &uniforms,
    )?;
    kernel_signature(&mut source, entry);
    source.push_str("    if (gid >= u.total_elements) { return; }\n");

    if rank > 0 {
        source.push_str(&format!("    var coord: array<i32, {rank_len}>;\n"));
        source.push_str("    var remaining: i32 = gid;\n");
        for dim in (0..rank).rev() {
            source.push_str(&format!(
                "    coord[{dim}] = remaining % u.extents[{dim}]; remaining = remaining / u.extents[{dim}];\n"
            ));
        }
    }

    for (index, gather_slot) in slots.iter().enumerate() {
        source.push_str(&format!(
            "    var off{index}: i32 = u.operand_base[{index}];\n"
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
        "    var scratch: array<{element_type}, {}>;\n",
        operand_count.max(1)
    ));
    for index in 0..operand_count {
        let codec = quantized.get(index).copied().flatten();
        let offset_expr = if codec.is_some() {
            push_packed_physical_offset(&mut source, "    ", index)
        } else {
            format!("off{index}")
        };
        let expr = wgsl_operand_read(index, &offset_expr, codec);
        let read = read_cast(element_type, &expr);
        source.push_str(&format!("    scratch[{index}] = {read};\n"));
    }

    let result = push_body_steps(&mut source, resolved.element_body(), "    ", element_type);
    let stored = write_cast(element_type, &result);
    source.push_str(&format!("    out[gid] = {stored};\n"));
    source.push_str("}\n");
    Ok(source)
}

fn render_reduce(
    resolved: &BoundOp,
    entry: &str,
    element_type: &str,
    quantized: &[Option<Codec>],
) -> Result<String, EmitError> {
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
    // `omega::msl::render_reduce`'s own doc: a non-empty `epilogue_broadcast_
    // axes` (`bind::BoundOpKind::Reduce::epilogue_broadcast_axes`'s own doc,
    // the RMSNorm-shaped `x * inv_rms` "broadcast-reduce" epilogue) needs
    // `epilogue_operand_strides`/the output write widened to the FULL
    // pre-reduction rank -- this renderer still declares/addresses that
    // uniform at `output_rank` alone below, so reject at bind time rather
    // than emit a kernel that reads or writes the wrong element count, the
    // same "no renderer, reject" contract Metal used before its own
    // broadcast-reduce write landed.
    if !epilogue_broadcast_axes.is_empty() {
        return Err(EmitError::EpilogueNotSupported {
            node: resolved.node,
            reason: "the broadcast-reduce epilogue (epilogue_broadcast_axes) has no WGSL renderer yet",
        });
    }
    let rank = resolved.extents.len();
    let rank_len = rank.max(1);
    let operand_count = resolved.operands().len();
    let output_rank = output_axes.len();
    let output_rank_len = output_rank.max(1);
    let reduce_dims = reduction_dims(resolved, output_axes);
    let reduce_rank = reduce_dims.len();
    let reduce_rank_len = reduce_rank.max(1);
    let gather_total = gather_count(resolved);
    let slots = gather_slots(resolved);
    let epilogue_operand_count = epilogue_operands.len();

    let mut uniforms = String::new();
    uniforms.push_str("struct Uniforms {\n");
    uniforms.push_str("    output_total: i32,\n");
    uniforms.push_str("    reduction_total: i32,\n");
    uniforms.push_str(&format!(
        "    output_extents: array<i32, {output_rank_len}>,\n"
    ));
    uniforms.push_str(&format!(
        "    reduction_extents: array<i32, {reduce_rank_len}>,\n"
    ));
    uniforms.push_str(&format!("    operand_base: array<i32, {operand_count}>,\n"));
    uniforms.push_str(&format!(
        "    operand_strides: array<array<i32, {rank_len}>, {operand_count}>,\n"
    ));
    push_packed_row_uniform_fields(&mut uniforms, operand_count, quantized);
    uniforms.push_str("    out_base: i32,\n");
    uniforms.push_str(&format!("    out_strides: array<i32, {rank_len}>,\n"));
    if epilogue_operand_count > 0 {
        uniforms.push_str(&format!(
            "    epilogue_operand_base: array<i32, {epilogue_operand_count}>,\n"
        ));
        uniforms.push_str(&format!(
            "    epilogue_operand_strides: array<array<i32, {output_rank_len}>, {epilogue_operand_count}>,\n"
        ));
    }
    push_gather_uniform_fields(&mut uniforms, gather_total, rank_len);
    uniforms.push_str("};\n");

    let mut source = String::new();
    preamble(
        &mut source,
        operand_count,
        epilogue_operand_count,
        gather_total,
        quantized,
        element_type,
        &uniforms,
    )?;
    kernel_signature(&mut source, entry);
    source.push_str("    if (gid >= u.output_total) { return; }\n");

    source.push_str(&format!("    var full_coord: array<i32, {rank_len}>;\n"));
    for dim in 0..rank {
        source.push_str(&format!("    full_coord[{dim}] = 0;\n"));
    }

    if output_rank > 0 {
        source.push_str(&format!(
            "    var output_coord: array<i32, {output_rank_len}>;\n"
        ));
        source.push_str("    var remaining: i32 = gid;\n");
        for index in (0..output_rank).rev() {
            source.push_str(&format!(
                "    output_coord[{index}] = remaining % u.output_extents[{index}]; \
                 remaining = remaining / u.output_extents[{index}];\n"
            ));
        }
        for (index, dim) in output_axes.iter().enumerate() {
            source.push_str(&format!("    full_coord[{dim}] = output_coord[{index}];\n"));
        }
    }

    let (init_expr, seeded_init) = fold_init_tokens(*init);
    source.push_str(&format!(
        "    var accumulator: {element_type} = {init_expr};\n"
    ));
    source.push_str(&format!("    var seeded: bool = {seeded_init};\n"));

    source.push_str("    for (var r: i32 = 0; r < u.reduction_total; r = r + 1) {\n");
    if reduce_rank > 0 {
        source.push_str(&format!(
            "        var reduction_coord: array<i32, {reduce_rank_len}>;\n"
        ));
        source.push_str("        var remaining_r: i32 = r;\n");
        for index in (0..reduce_rank).rev() {
            source.push_str(&format!(
                "        reduction_coord[{index}] = remaining_r % u.reduction_extents[{index}]; \
                 remaining_r = remaining_r / u.reduction_extents[{index}];\n"
            ));
        }
        for (index, dim) in reduce_dims.iter().enumerate() {
            source.push_str(&format!(
                "        full_coord[{dim}] = reduction_coord[{index}];\n"
            ));
        }
    }

    for (index, gather_slot) in slots.iter().enumerate() {
        source.push_str(&format!(
            "        var off{index}: i32 = u.operand_base[{index}];\n"
        ));
        for dim in 0..rank {
            source.push_str(&format!(
                "        off{index} += full_coord[{dim}] * u.operand_strides[{index}][{dim}];\n"
            ));
        }
        if let Some(slot) = gather_slot {
            push_gather_fetch(
                &mut source,
                index,
                *slot,
                rank,
                "full_coord",
                &format!("off{index}"),
            );
        }
    }
    source.push_str(&format!(
        "        var scratch: array<{element_type}, {}>;\n",
        operand_count.max(1)
    ));
    for index in 0..operand_count {
        let codec = quantized.get(index).copied().flatten();
        let offset_expr = if codec.is_some() {
            push_packed_physical_offset(&mut source, "        ", index)
        } else {
            format!("off{index}")
        };
        let expr = wgsl_operand_read(index, &offset_expr, codec);
        let read = read_cast(element_type, &expr);
        source.push_str(&format!("        scratch[{index}] = {read};\n"));
    }
    let value_expr = push_body_steps(
        &mut source,
        resolved.element_body(),
        "        ",
        element_type,
    );
    source.push_str(&format!(
        "        let value: {element_type} = {value_expr};\n"
    ));
    let combine_expr = scalar_op_expr(*reduce_op, &["accumulator", "value"]);
    source.push_str(&format!(
        "        accumulator = select(value, {combine_expr}, seeded);\n"
    ));
    source.push_str("        seeded = true;\n");
    source.push_str("    }\n");

    source.push_str("    var out_offset: i32 = u.out_base;\n");
    for dim in 0..rank {
        source.push_str(&format!(
            "    out_offset += full_coord[{dim}] * u.out_strides[{dim}];\n"
        ));
    }
    push_reduce_epilogue_write(
        &mut source,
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
    source.push_str("}\n");
    Ok(source)
}

/// The SIMD-group-cooperative fold: `width` lanes (one whole workgroup, see
/// [`cooperative_kernel_signature`]) split one output element's reduction
/// axis, each striding through `reduction_total` by `width` so every
/// element is visited by exactly one lane, then combine via
/// [`subgroup_combine_fn`] — the WGSL counterpart of
/// `crate::msl::push_cooperative_reduce_body`'s general (non-packed,
/// non-tiled) path. Only lane 0 writes the result, and only lane 0 seeds
/// from the `BoundOp`'s real `ReduceInit`; every other lane seeds from
/// [`cooperative_identity_token`] so the true seed folds into the group
/// exactly once. Never called with a gathered operand (see
/// `reduce_is_cooperative`'s own doc), so no fault/indices plumbing here.
fn render_reduce_cooperative(
    resolved: &BoundOp,
    entry: &str,
    element_type: &str,
    quantized: &[Option<Codec>],
    width: u32,
) -> Result<String, EmitError> {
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
    let epilogue_operand_count = epilogue_operands.len();

    let mut uniforms = String::new();
    uniforms.push_str("struct Uniforms {\n");
    uniforms.push_str("    output_total: i32,\n");
    uniforms.push_str("    reduction_total: i32,\n");
    uniforms.push_str(&format!(
        "    output_extents: array<i32, {output_rank_len}>,\n"
    ));
    uniforms.push_str(&format!(
        "    reduction_extents: array<i32, {reduce_rank_len}>,\n"
    ));
    uniforms.push_str(&format!("    operand_base: array<i32, {operand_count}>,\n"));
    uniforms.push_str(&format!(
        "    operand_strides: array<array<i32, {rank_len}>, {operand_count}>,\n"
    ));
    push_packed_row_uniform_fields(&mut uniforms, operand_count, quantized);
    uniforms.push_str("    out_base: i32,\n");
    uniforms.push_str(&format!("    out_strides: array<i32, {rank_len}>,\n"));
    if epilogue_operand_count > 0 {
        uniforms.push_str(&format!(
            "    epilogue_operand_base: array<i32, {epilogue_operand_count}>,\n"
        ));
        uniforms.push_str(&format!(
            "    epilogue_operand_strides: array<array<i32, {output_rank_len}>, {epilogue_operand_count}>,\n"
        ));
    }
    uniforms.push_str("};\n");

    let mut source = String::new();
    // no gather ever reaches here (see this function's own doc), so `quantized`
    // is the only per-operand table `preamble` needs and `gather_count` is 0.
    preamble(
        &mut source,
        operand_count,
        epilogue_operand_count,
        0,
        quantized,
        element_type,
        &uniforms,
    )?;
    cooperative_kernel_signature(&mut source, entry, width);

    source.push_str(&format!("    let output_index: i32 = gid / {width};\n"));
    source.push_str("    if (output_index >= u.output_total) { return; }\n");

    source.push_str(&format!("    var full_coord: array<i32, {rank_len}>;\n"));
    for dim in 0..rank {
        source.push_str(&format!("    full_coord[{dim}] = 0;\n"));
    }

    if is_broadcast_epilogue {
        source.push_str("    var remaining: i32 = output_index;\n");
        for index in (0..rank).rev() {
            source.push_str(&format!(
                "    full_coord[{index}] = remaining % u.output_extents[{index}]; \
                 remaining = remaining / u.output_extents[{index}];\n"
            ));
        }
    } else if output_rank > 0 {
        source.push_str(&format!(
            "    var output_coord: array<i32, {output_rank_len}>;\n"
        ));
        source.push_str("    var remaining: i32 = output_index;\n");
        for index in (0..output_rank).rev() {
            source.push_str(&format!(
                "    output_coord[{index}] = remaining % u.output_extents[{index}]; \
                 remaining = remaining / u.output_extents[{index}];\n"
            ));
        }
        for (index, dim) in output_axes.iter().enumerate() {
            source.push_str(&format!("    full_coord[{dim}] = output_coord[{index}];\n"));
        }
    }

    let (init_expr, seeded_init) = fold_init_tokens(*init);
    let identity = cooperative_identity_token(resolved.node, *reduce_op)?;
    source.push_str(&format!("    var accumulator: {element_type};\n"));
    source.push_str("    var seeded: bool;\n");
    source.push_str("    if (lane == 0u) {\n");
    source.push_str(&format!("        accumulator = {init_expr};\n"));
    source.push_str(&format!("        seeded = {seeded_init};\n"));
    source.push_str("    } else {\n");
    source.push_str(&format!("        accumulator = {identity};\n"));
    source.push_str("        seeded = true;\n");
    source.push_str("    }\n");

    source.push_str(&format!(
        "    for (var r: i32 = i32(lane); r < u.reduction_total; r = r + {width}) {{\n"
    ));
    if reduce_rank > 0 {
        source.push_str(&format!(
            "        var reduction_coord: array<i32, {reduce_rank_len}>;\n"
        ));
        source.push_str("        var remaining_r: i32 = r;\n");
        for index in (0..reduce_rank).rev() {
            source.push_str(&format!(
                "        reduction_coord[{index}] = remaining_r % u.reduction_extents[{index}]; \
                 remaining_r = remaining_r / u.reduction_extents[{index}];\n"
            ));
        }
        if is_broadcast_epilogue {
            source.push_str(&format!(
                "        var reduce_full_coord: array<i32, {rank_len}> = full_coord;\n"
            ));
            for (index, dim) in reduce_dims.iter().enumerate() {
                source.push_str(&format!(
                    "        reduce_full_coord[{dim}] = reduction_coord[{index}];\n"
                ));
            }
        } else {
            for (index, dim) in reduce_dims.iter().enumerate() {
                source.push_str(&format!(
                    "        full_coord[{dim}] = reduction_coord[{index}];\n"
                ));
            }
        }
    }

    for index in 0..operand_count {
        source.push_str(&format!(
            "        var off{index}: i32 = u.operand_base[{index}];\n"
        ));
        for dim in 0..rank {
            let coordinate = if is_broadcast_epilogue {
                "reduce_full_coord"
            } else {
                "full_coord"
            };
            source.push_str(&format!(
                "        off{index} += {coordinate}[{dim}] * u.operand_strides[{index}][{dim}];\n"
            ));
        }
    }
    source.push_str(&format!(
        "        var scratch: array<{element_type}, {}>;\n",
        operand_count.max(1)
    ));
    for index in 0..operand_count {
        let codec = quantized.get(index).copied().flatten();
        let offset_expr = if codec.is_some() {
            push_packed_physical_offset(&mut source, "        ", index)
        } else {
            format!("off{index}")
        };
        let expr = wgsl_operand_read(index, &offset_expr, codec);
        let read = read_cast(element_type, &expr);
        source.push_str(&format!("        scratch[{index}] = {read};\n"));
    }
    let value_expr = push_body_steps(
        &mut source,
        resolved.element_body(),
        "        ",
        element_type,
    );
    source.push_str(&format!(
        "        let value: {element_type} = {value_expr};\n"
    ));
    let combine_expr = scalar_op_expr(*reduce_op, &["accumulator", "value"]);
    source.push_str(&format!(
        "        accumulator = select(value, {combine_expr}, seeded);\n"
    ));
    source.push_str("        seeded = true;\n");
    source.push_str("    }\n");

    if *reduce_op == ScalarOp::Add {
        let mut shift = width / 2;
        while shift > 0 {
            source.push_str(&format!(
                "    let shuffled_{shift}: {element_type} = subgroupShuffleDown(accumulator, {shift}u);\n"
            ));
            source.push_str(&format!(
                "    accumulator = accumulator + shuffled_{shift};\n"
            ));
            shift /= 2;
        }
        source.push_str(&format!("    let reduced: {element_type} = accumulator;\n"));
    } else {
        let combine_fn = subgroup_combine_fn(resolved.node, *reduce_op)?;
        source.push_str(&format!(
            "    let reduced: {element_type} = {combine_fn}(accumulator);\n"
        ));
    }
    source.push_str("    if (lane == 0u) {\n");
    source.push_str("        var out_offset: i32 = u.out_base;\n");
    for dim in 0..rank {
        source.push_str(&format!(
            "        out_offset += full_coord[{dim}] * u.out_strides[{dim}];\n"
        ));
    }
    push_reduce_epilogue_write(
        &mut source,
        epilogue_body,
        epilogue_operands,
        output_rank,
        element_type,
        "        ",
        |dim| {
            if is_broadcast_epilogue {
                format!("full_coord[{dim}]")
            } else if output_rank > 0 {
                format!("output_coord[{dim}]")
            } else {
                "0".to_string()
            }
        },
        "reduced",
        "out_offset",
    );
    source.push_str("    }\n");
    source.push_str("}\n");
    Ok(source)
}

/// WGSL spelling for a literal `f32` — the counterpart of
/// `crate::msl::msl_literal`. NaN/infinity have no portable WGSL literal
/// spelling (WGSL float literals must be finite), so they are bitcast from
/// their exact IEEE-754 bit pattern, the same trick [`fold_init_tokens`]
/// already uses for `ReduceInit::NegativeInfinity`/`PositiveInfinity`.
fn wgsl_literal(value: f32) -> String {
    if value.is_nan() {
        return "bitcast<f32>(0x7fc00000u)".to_string();
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            "bitcast<f32>(0xff800000u)".to_string()
        } else {
            "bitcast<f32>(0x7f800000u)".to_string()
        };
    }
    format!("{value:?}")
}

/// [`BoundOpKind::Iota`]'s kernel: the output value at each position is the
/// thread's own grid coordinate — the WGSL counterpart of
/// `crate::msl::render_iota`. No operand buffers, no body; every kernel
/// already computes `gid`, so there is nothing to derive beyond widening it
/// to the output buffer's `f32`.
fn render_iota(resolved: &BoundOp, entry: &str) -> Result<String, EmitError> {
    let mut uniforms = String::new();
    uniforms.push_str("struct Uniforms {\n    total_elements: i32,\n};\n");

    let mut source = String::new();
    preamble(&mut source, 0, 0, 0, &[], "f32", &uniforms)?;
    kernel_signature(&mut source, entry);
    source.push_str("    if (gid >= u.total_elements) { return; }\n");
    source.push_str("    out[gid] = f32(gid);\n");
    source.push_str("}\n");
    let _ = resolved;
    Ok(source)
}

/// [`BoundOpKind::Constant`]'s kernel: every output element is the same
/// literal `value`, no operand buffers and no per-element compute at all —
/// the WGSL counterpart of `crate::msl::render_iota`'s sibling for a
/// constant-fill node. The output buffer is always `array<f32>` regardless
/// of the node's own dtype (see the module doc's "f16 here is COMPUTE only"
/// note), so this writes the literal directly with no `element_type` cast to
/// thread through.
fn render_constant(resolved: &BoundOp, entry: &str, value: f32) -> Result<String, EmitError> {
    let mut uniforms = String::new();
    uniforms.push_str("struct Uniforms {\n    total_elements: i32,\n};\n");

    let mut source = String::new();
    preamble(&mut source, 0, 0, 0, &[], "f32", &uniforms)?;
    kernel_signature(&mut source, entry);
    source.push_str("    if (gid >= u.total_elements) { return; }\n");
    let literal = wgsl_literal(value);
    source.push_str(&format!("    out[gid] = {literal};\n"));
    source.push_str("}\n");
    let _ = resolved;
    Ok(source)
}

fn render_scan(resolved: &BoundOp, entry: &str, element_type: &str) -> Result<String, EmitError> {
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

    let mut uniforms = String::new();
    uniforms.push_str("struct Uniforms {\n");
    uniforms.push_str("    outer_total: i32,\n");
    uniforms.push_str("    inner_len: i32,\n");
    uniforms.push_str(&format!(
        "    outer_extents: array<i32, {outer_rank_len}>,\n"
    ));
    uniforms.push_str(&format!("    operand_base: array<i32, {operand_count}>,\n"));
    uniforms.push_str(&format!(
        "    operand_strides: array<array<i32, {rank_len}>, {operand_count}>,\n"
    ));
    uniforms.push_str("    out_base: i32,\n");
    uniforms.push_str(&format!("    out_strides: array<i32, {rank_len}>,\n"));
    uniforms.push_str("};\n");

    let mut source = String::new();
    preamble(
        &mut source,
        operand_count,
        0,
        0,
        &alloc::vec![None; operand_count],
        element_type,
        &uniforms,
    )?;
    kernel_signature(&mut source, entry);
    // `crate::msl`'s own `push_serial_reduce_body`/`run_scan` (the CPU
    // oracle) carry ONE accumulator across every outer line, not one per
    // line -- `cpu::run_scan` declares `accumulator`/`seeded` OUTSIDE its
    // `outer_flat` loop. A scan is therefore not embarrassingly parallel
    // across outer lines the way a reduce is: this dispatches exactly one
    // thread (see `grid_threads`'s own doc) that walks every outer line
    // serially, matching that accumulator-persistence exactly.
    source.push_str("    if (gid != 0) { return; }\n");

    let (init_expr, seeded_init) = fold_init_tokens(*init);
    source.push_str(&format!(
        "    var accumulator: {element_type} = {init_expr};\n"
    ));
    source.push_str(&format!("    var seeded: bool = {seeded_init};\n"));

    source.push_str("    for (var outer: i32 = 0; outer < u.outer_total; outer = outer + 1) {\n");
    if outer_rank > 0 {
        source.push_str(&format!(
            "        var outer_coord: array<i32, {outer_rank_len}>;\n"
        ));
        source.push_str("        var remaining: i32 = outer;\n");
        for dim in (0..outer_rank).rev() {
            source.push_str(&format!(
                "        outer_coord[{dim}] = remaining % u.outer_extents[{dim}]; \
                 remaining = remaining / u.outer_extents[{dim}];\n"
            ));
        }
    }
    for index in 0..operand_count {
        source.push_str(&format!(
            "        var running{index}: i32 = u.operand_base[{index}];\n"
        ));
        for dim in 0..outer_rank {
            source.push_str(&format!(
                "        running{index} += outer_coord[{dim}] * u.operand_strides[{index}][{dim}];\n"
            ));
        }
    }
    source.push_str("        var out_running: i32 = u.out_base;\n");
    for dim in 0..outer_rank {
        source.push_str(&format!(
            "        out_running += outer_coord[{dim}] * u.out_strides[{dim}];\n"
        ));
    }

    source.push_str("        for (var step: i32 = 0; step < u.inner_len; step = step + 1) {\n");
    source.push_str(&format!(
        "            var scratch: array<{element_type}, {}>;\n",
        operand_count.max(1)
    ));
    for index in 0..operand_count {
        let read = read_cast(element_type, &format!("in{index}[running{index}]"));
        source.push_str(&format!("            scratch[{index}] = {read};\n"));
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
        "            let value: {element_type} = {value_expr};\n"
    ));
    let combine_expr = scalar_op_expr(*reduce_op, &["accumulator", "value"]);
    source.push_str(&format!(
        "            accumulator = select(value, {combine_expr}, seeded);\n"
    ));
    source.push_str("            seeded = true;\n");
    let stored = write_cast(element_type, "accumulator");
    source.push_str(&format!("            out[out_running] = {stored};\n"));
    source.push_str(&format!(
        "            out_running += u.out_strides[{last_dim}];\n"
    ));
    source.push_str("        }\n");
    source.push_str("    }\n");
    source.push_str("}\n");
    Ok(source)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use proxima_numeric::{DType, NumericPolicy};
    use proxima_tensor::{Extent, IndexMap, Op, ScalarOp, append, bind, infer, map};

    use super::*;
    use crate::fixture_format::reading_packed;

    #[test]
    fn wgsl_hardware_rows_are_the_word_wide_rows_without_the_narrow_float_extension() {
        let spelled = HardwareScalar::rows()
            .filter(|row| Wgsl::default().scalar(*row).is_some())
            .fold(0_u32, |mask, row| mask | (1 << row.index()));

        let (rows, word) = hardware_facts_for(WgslCaps::default());

        assert_ne!(spelled, 0, "wgsl spells its word row");
        assert_eq!(rows, spelled);
        assert_eq!(word, Some(Wgsl::default().word().layout()));
        assert_eq!(
            crate::wgpu_driver::executes_for_caps(&WgslCaps::default()).hardware_rows,
            spelled
        );
    }

    fn lowered(mut op: BoundOp, caps: WgslCaps, policy: NumericPolicy) -> BoundOp {
        let executes = crate::wgpu_driver::executes_for_caps(&caps);
        crate::lowering::lower(core::slice::from_mut(&mut op), policy, &executes);
        op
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
    fn elementwise_tanh_emits_wgsl_with_the_expected_shape() {
        let bound = elementwise_tanh_op(8);
        let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("emit succeeds");
        assert!(kernel.source.contains("@compute"));
        assert!(kernel.source.contains("tanh("));
        assert_eq!(kernel.bindings.len(), 3);
        assert_eq!(kernel.threads, 8);
    }

    #[test]
    fn elementwise_reading_a_float_operand_into_a_half_op_converts_the_read() {
        let mut program = Vec::new();
        let float_source = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(8)],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT16,
                body: ScalarOp::Tanh,
                operands: vec![(float_source, IndexMap::Affine(map::projection(1, &[0])))],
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
        let op = bound.into_iter().next().expect("one bound op");
        let caps = WgslCaps {
            shader_f16: true,
            ..WgslCaps::default()
        };
        let own = type_token(op.node, op.dtype, &dialect_of(caps))
            .expect("the op's own dtype renders under these caps");
        let kernel =
            emit_wgsl(&op, caps).expect("an operand of another dtype than the op's own emits");
        assert!(
            kernel.source.contains(&format!("scratch[0] = {own}(")),
            "the operand read is converted to the op's scalar: {}",
            kernel.source
        );
    }

    #[test]
    fn same_structure_different_extents_yield_identical_source() {
        let small = emit_wgsl(&elementwise_tanh_op(4), WgslCaps::default()).expect("emit succeeds");
        let large =
            emit_wgsl(&elementwise_tanh_op(4096), WgslCaps::default()).expect("emit succeeds");
        assert_eq!(small.source, large.source);
        assert_ne!(small.threads, large.threads);
    }

    #[test]
    fn erf_emits_the_polynomial_helper() {
        let mut program = Vec::new();
        let source = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(4)],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Erf,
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
        let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("emit succeeds");
        assert!(kernel.source.contains("fn proxima_erf"));
        assert!(kernel.source.contains("proxima_erf(scratch[0])"));
    }

    #[test]
    fn a_float16_node_is_rejected() {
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
        let bound = bound.into_iter().next().expect("one bound op");
        let error =
            emit_wgsl(&bound, WgslCaps::default()).expect_err("f16 is rejected without shader_f16");
        assert!(matches!(error, EmitError::UnsupportedDType { .. }));
    }

    #[test]
    fn a_float16_node_renders_through_enable_f16_when_the_capability_is_set() {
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
        let bound = bound.into_iter().next().expect("one bound op");
        let caps = WgslCaps {
            shader_f16: true,
            ..WgslCaps::default()
        };
        let kernel = emit_wgsl(&bound, caps).expect("f16 emits when shader_f16 is set");
        assert!(kernel.source.starts_with("enable f16;\n"));
        assert!(kernel.source.contains("tanh("));
        assert!(
            kernel.source.contains("f16(in0[off0])"),
            "operand read must cast f32 down to f16"
        );
        assert!(
            kernel.source.contains("out[gid] = f32("),
            "output write must cast f16 back up to f32"
        );
        let without = hardware_facts_for(WgslCaps::default());
        let with = hardware_facts_for(caps);
        assert_eq!(with, render::hardware_facts(&dialect_of(caps)));
        assert_eq!(
            (with.0 & !without.0).count_ones(),
            1,
            "the extension adds one row"
        );
        assert_eq!(with.0 & without.0, without.0);
        assert_eq!(
            crate::wgpu_driver::executes_for_caps(&caps).hardware_rows,
            with.0
        );
    }

    #[test]
    fn a_bfloat16_node_collapses_to_f32_compute() {
        let mut program = Vec::new();
        let source = append(
            &mut program,
            Op::Input {
                dtype: DType::BFLOAT16,
                shape: vec![Extent::Static(4)],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::BFLOAT16,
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
        let kernel =
            emit_wgsl(&bound, WgslCaps::default()).expect("bf16 collapses to f32 unconditionally");
        assert!(!kernel.source.contains("enable f16"));
        assert!(kernel.source.contains("var scratch: array<f32, 1>"));
    }

    /// `sum_k lhs[m, k] * rhs[k, n]` — the matmul shape `reduce_is_cooperative`
    /// selects for.
    fn matmul_reduce_op(m: u32, k: u32, n: u32) -> BoundOp {
        use proxima_tensor::{Reduce, ReduceInit};

        let mut program = Vec::new();
        let lhs = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(m), Extent::Static(k)],
                name: None,
            },
        );
        let rhs = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(k), Extent::Static(n)],
                name: None,
            },
        );
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: vec![
                    (lhs, IndexMap::Affine(map::projection(3, &[0, 2]))),
                    (rhs, IndexMap::Affine(map::projection(3, &[2, 1]))),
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
                name: Some("matmul".into()),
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
        bound
            .into_iter()
            .next_back()
            .expect("one bound op (the reduce)")
    }

    #[test]
    fn a_cooperative_reduce_renders_subgroup_builtins_and_a_matching_workgroup_size() {
        let bound = matmul_reduce_op(4, 37, 3);
        let caps = WgslCaps {
            subgroup_size: Some(32),
            ..WgslCaps::default()
        };
        let kernel = emit_wgsl(
            &lowered(bound.clone(), caps, NumericPolicy::llama_relaxed()),
            caps,
        )
        .expect("cooperative reduce emits");
        assert!(kernel.source.contains("@workgroup_size(32)"));
        assert!(
            kernel
                .source
                .contains("@builtin(subgroup_invocation_id) lane: u32")
        );
        assert!(
            kernel
                .source
                .contains("subgroupShuffleDown(accumulator, 16u)")
        );
        assert!(kernel.source.contains("shuffled_1"));
        assert!(!kernel.source.contains("subgroupAdd"));
        assert_eq!(kernel.workgroup_size, 32);
        // one whole subgroup dispatched per output element (m * n = 12).
        assert_eq!(kernel.threads, 12 * 32);

        let exact = emit_wgsl(&lowered(bound, caps, NumericPolicy::bit_exact()), caps)
            .expect("bit-exact reduce emits");
        assert!(!exact.source.contains("subgroupShuffleDown"));
        assert_eq!(exact.workgroup_size, WORKGROUP_SIZE);
    }

    #[test]
    fn without_a_confirmed_subgroup_width_the_same_reduce_stays_serial() {
        let bound = matmul_reduce_op(4, 37, 3);
        let caps = WgslCaps::default();
        let bound = lowered(bound, caps, NumericPolicy::llama_relaxed());
        let kernel = emit_wgsl(&bound, caps).expect("serial reduce emits");
        assert!(!kernel.source.contains("subgroupAdd"));
        assert!(kernel.source.contains("@workgroup_size(64)"));
        assert_eq!(kernel.workgroup_size, WORKGROUP_SIZE);
        assert_eq!(kernel.threads, 12);
    }

    /// This census's own finding: `packed_element_fn` (this module's own
    /// codec-dependent body renderer, `q4k_element`/`q5k_element`/...)
    /// already emitted a distinct body per codec, but `entry_name` never
    /// said so before `crate::identity::kernel_identity` folded the codec
    /// digits in for every language. `crate::wgpu_driver::pipeline_for`
    /// keys its whole `PIPELINE_CACHE`-equivalent on `entry` alone, so two
    /// operands differing only in codec would have silently shared one
    /// compiled pipeline.
    #[test]
    fn packed_codec_changes_emitted_source_and_the_entry_name() {
        let bound = matmul_reduce_op(4, 256, 5);
        let weight_node = bound.operands()[0].0;

        let q4k = reading_packed(bound.clone(), weight_node, Codec::Q4K);
        let q5k = reading_packed(bound.clone(), weight_node, Codec::Q5K);

        let kernel_q4k = emit_wgsl(&q4k, WgslCaps::default()).expect("q4k emits");
        let kernel_q5k = emit_wgsl(&q5k, WgslCaps::default()).expect("q5k emits");

        assert_ne!(
            kernel_q4k.source, kernel_q5k.source,
            "packed_element_fn must render a distinct body per codec"
        );
        assert_ne!(
            kernel_q4k.entry, kernel_q5k.entry,
            "two operands differing only in packed codec must never share one cached wgpu \
             pipeline (wgpu_driver::pipeline_for keys on `entry` alone)"
        );
    }

    #[test]
    fn iota_emits_the_thread_coordinate_with_no_operand_bindings() {
        let mut program = Vec::new();
        append(
            &mut program,
            Op::Iota {
                dtype: DType::FLOAT32,
                extent: Extent::Static(6),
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
        let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("iota emits");
        assert!(kernel.source.contains("out[gid] = f32(gid);"));
        assert_eq!(
            kernel.bindings.len(),
            2,
            "output + uniforms, no operand bindings"
        );
        assert_eq!(kernel.threads, 6);
    }

    #[test]
    fn constant_emits_the_literal_with_no_operand_bindings() {
        let mut program = Vec::new();
        append(
            &mut program,
            Op::Constant {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(4)],
                value: -1.0e9,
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
        let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("constant emits");
        assert!(kernel.source.contains("out[gid] = -1000000000.0;"));
        assert_eq!(
            kernel.bindings.len(),
            2,
            "output + uniforms, no operand bindings"
        );
        assert_eq!(kernel.threads, 4);
    }

    #[test]
    fn a_nan_constant_emits_a_bitcast_not_a_bare_literal() {
        assert_eq!(wgsl_literal(f32::NAN), "bitcast<f32>(0x7fc00000u)");
        assert_eq!(wgsl_literal(f32::NEG_INFINITY), "bitcast<f32>(0xff800000u)");
        assert_eq!(wgsl_literal(f32::INFINITY), "bitcast<f32>(0x7f800000u)");
    }

    #[test]
    fn render_reduce_rejects_an_elementwise_bound_op() {
        let bound = elementwise_tanh_op(8);
        let error = render_reduce(&bound, "entry", "f32", &[None])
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
    /// reduced axis) -- this renderer's `epilogue_operand_strides` uniform
    /// is still declared at `output_rank` alone, so it must reject with a
    /// typed error rather than emit a kernel that reads or writes the wrong
    /// element count, the same contract Metal's `render_reduce` held before
    /// its own broadcast-reduce write landed.
    #[test]
    fn render_reduce_rejects_a_broadcast_reduce_epilogue() {
        let mut bound = matmul_reduce_op(4, 8, 4);
        let BoundOpKind::Reduce {
            epilogue_broadcast_axes,
            ..
        } = &mut bound.kind
        else {
            panic!("matmul_reduce_op always builds a Keep::Reduce fold")
        };
        epilogue_broadcast_axes.push(1);

        let error = render_reduce(&bound, "entry", "f32", &[None])
            .expect_err("a broadcast-reduce epilogue has no WGSL renderer yet");
        assert!(
            matches!(error, EmitError::EpilogueNotSupported { .. }),
            "{error}"
        );
    }

    #[test]
    fn render_reduce_cooperative_rejects_an_elementwise_bound_op() {
        let bound = elementwise_tanh_op(8);
        let error = render_reduce_cooperative(&bound, "entry", "f32", &[None], 32)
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

    #[test]
    fn render_scan_rejects_an_elementwise_bound_op() {
        let bound = elementwise_tanh_op(8);
        let error = render_scan(&bound, "entry", "f32")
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
    fn subgroup_combine_fn_rejects_a_non_cooperative_reduce_op() {
        let bound = elementwise_tanh_op(8);
        let error = subgroup_combine_fn(bound.node, ScalarOp::Subtract)
            .expect_err("subtract is not associative-commutative");
        assert!(matches!(
            error,
            EmitError::NonCooperativeReduceOp { op: "subtract", .. }
        ));
    }

    #[test]
    fn a_grid_the_i32_gid_can_index_is_emitted() {
        let bound = matmul_reduce_op(40_000, 4, 50_000);

        let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("2e9 threads fit an i32 gid");

        assert_eq!(kernel.threads, 40_000 * 50_000);
        assert!(kernel.threads <= i32::MAX as u64);
    }

    #[test]
    fn a_grid_past_the_i32_gid_is_rejected_because_wgsl_has_no_wider_integer() {
        let bound = matmul_reduce_op(70_000, 4, 70_000);

        let rejected = emit_wgsl(&bound, WgslCaps::default());

        assert!(
            matches!(
                rejected,
                Err(EmitError::GridExceedsThreadIndex { threads, limit, .. })
                    if threads == 70_000 * 70_000 && limit == i32::MAX as u64
            ),
            "{rejected:?}"
        );
    }

    #[test]
    fn a_thread_count_that_wraps_u64_is_rejected_instead_of_truncated() {
        let bound = BoundOp::new(
            NodeId(0),
            DType::FLOAT32,
            vec![u64::from(u32::MAX), u64::from(u32::MAX), 8],
            BoundOpKind::Iota,
        );

        let rejected = emit_wgsl(&bound, WgslCaps::default());

        assert!(
            matches!(
                rejected,
                Err(EmitError::GridExceedsThreadIndex {
                    threads: u64::MAX,
                    ..
                })
            ),
            "{rejected:?}"
        );
    }

    #[test]
    fn a_grid_whose_padded_last_workgroup_reaches_the_i32_limit_is_rejected() {
        let padded_past = elementwise_tanh_op(i32::MAX as u32);
        let padded_exactly_to_the_limit = elementwise_tanh_op(i32::MAX as u32 + 1 - WORKGROUP_SIZE);

        let rejected = emit_wgsl(&padded_past, WgslCaps::default());
        let accepted = emit_wgsl(&padded_exactly_to_the_limit, WgslCaps::default());

        assert!(
            matches!(rejected, Err(EmitError::GridExceedsThreadIndex { threads, .. }) if threads == i32::MAX as u64),
            "i32::MAX threads pad to 2^31, past the padded-count limit of i32::MAX (one \
             workgroup stricter than the largest gid, 2^31 - 1, strictly needs): {rejected:?}"
        );
        assert_eq!(
            accepted
                .expect(
                    "a grid already a whole number of workgroups, padded count 2^31 - 256, fits"
                )
                .threads,
            u64::from(i32::MAX as u32 + 1 - WORKGROUP_SIZE)
        );
    }
}
