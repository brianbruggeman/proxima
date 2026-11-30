//! Portable GPU execution driver over `wgpu`/WGSL — the same emit-then-drive
//! split `crate::metal` implements for Metal, one abstraction layer over:
//! [`crate::wgsl::emit_wgsl`] is the "how" (kernel source, buffer-index ->
//! data mapping, thread count), this module is "run it on a real device."
//!
//! # Execution model
//!
//! One [`wgpu::Device`]/[`wgpu::Queue`] pair acquired ONCE per [`WgpuPlan`]
//! (see [`plan`]), never per call — the same "device/queue setup is not free"
//! stance `crate::metal::device_and_queue`'s own doc measures. One
//! [`wgpu::CommandEncoder`] per [`execute_plan`] call, one dispatch per
//! [`proxima_tensor::BoundOp`] in program order, one `queue.submit`, one
//! blocking wait on the mapped readback buffer — mirroring `crate::metal`'s
//! own "one command buffer, one `commit`, one `waitUntilCompleted`" posture
//! (`crate::metal`'s module doc, "Execution model").
//!
//! # The async edge, confined
//!
//! `wgpu`'s device/adapter request and buffer-map calls are genuinely async
//! (they cross a process boundary on some backends). [`pollster::block_on`]
//! is used in exactly two places: [`plan`]'s one-time adapter/device
//! acquisition, and [`execute_plan`]'s end-of-call readback map. Every other
//! function in this module is synchronous — planning and dispatch never
//! await anything, matching this crate's box-free/no-async-runtime-dependency
//! stance for the rest of the emit-then-drive split.
//!
//! # Which blocks upload
//!
//! A [`proxima_tensor::QuantizedBlock::Float32`] block uploads as `f32`, and
//! every codec [`crate::wgsl`] renders an unpack body for -- `Q4_K`, `Q5_K`,
//! `Q6_K`, `Q8_0`, `Q4_0`, `Float16`, `BFloat16` -- uploads as its RAW PACKED
//! bytes and is decoded on the device, never dequantized on the host. That
//! set is exactly what [`LeafFormats::from_blocks`] resolves to a [`Codec`] at plan
//! time; any other codec (`Q3_K`, `Q2_K`, `Q5_1`, the IQ family -- CPU decode
//! paths with no WGSL kernel) is rejected with [`WgpuError::UnsupportedBlock`].

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::mem::size_of;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{OnceLock, mpsc};
use std::time::Instant;

use proxima_numeric::{DType, NumericPolicy};
use proxima_telemetry::counter;
use proxima_telemetry::metric::Counter;
use proxima_tensor::{
    BoundOp, BoundOpKind, Evaluated, Executes, Keep, Lookup, NodeId, Op, QuantizedBlock,
    ReduceLimits, Shapes, TensorError, resolve_named_blocks,
};

use crate::bind_plan::Bound;
use crate::config::{ResourceConstraints, RuntimeConfig};
use crate::error::EmitError;
use crate::lowering::{Binding, Codec, gather_count, reduction_dims};
use crate::wgsl::{WgslCaps, WgslKernel, emit_wgsl, hardware_facts_for};
use proxima_tensor::bind::LeafFormats;

/// How many adapter/device/queue triples [`acquire_device`] built — one per
/// [`WgpuPlan`]. A caller seeing this climb with the call count, rather than
/// sitting at the plan count, is re-planning a program it could have reused.
pub static DEVICE_ACQUISITIONS: Counter = Counter::new("omega.wgpu.device_acquisitions");
/// Reuses of an already-compiled pipeline, keyed by [`WgslKernel::entry`].
pub static PIPELINE_HITS: Counter = Counter::new("omega.wgpu.pipeline_hits");
/// WGSL compilations — each one is a `create_compute_pipeline` the plan had
/// no cached entry for. Mirrors `crate::metal`'s own hit/miss partition.
pub static PIPELINE_MISSES: Counter = Counter::new("omega.wgpu.pipeline_misses");
/// [`execute_plan`] calls, each one command encoder and one `queue.submit`.
pub static GPU_EXEC_CALLS: Counter = Counter::new("omega.wgpu.gpu_exec_calls");
/// `dispatch_workgroups` calls — one per [`proxima_tensor::BoundOp`] per
/// [`execute_plan`]. This is the count that says work reached the device,
/// where a wall-clock or utilization figure only says something did.
pub static DISPATCH_CALLS: Counter = Counter::new("omega.wgpu.dispatch_calls");
/// Blocks written to a device buffer, and their byte volume — the two halves
/// of "what did this plan actually upload".
pub static BLOCK_UPLOAD_CALLS: Counter = Counter::new("omega.wgpu.block_upload_calls");
pub static BLOCK_UPLOADED_BYTES: Counter = Counter::new("omega.wgpu.block_uploaded_bytes");
#[cfg(feature = "instrument")]
static PAYLOAD_ALLOCATIONS: Counter = Counter::new("omega.wgpu.payload_allocations");
#[cfg(feature = "instrument")]
static PAYLOAD_UPLOADS: Counter = Counter::new("omega.wgpu.payload_uploads");
#[cfg(feature = "instrument")]
static ENCODE_DISPATCHES: Counter = Counter::new("omega.wgpu.encode_dispatches");
#[cfg(feature = "instrument")]
static QUEUE_SUBMITS: Counter = Counter::new("omega.wgpu.queue_submits");

/// Snapshot and reset allocation, upload, dispatch and submit counters.
#[cfg(feature = "instrument")]
pub fn wgpu_stage_totals() -> (u64, u64, u64, u64) {
    (
        PAYLOAD_ALLOCATIONS.snapshot_and_reset(),
        PAYLOAD_UPLOADS.snapshot_and_reset(),
        ENCODE_DISPATCHES.snapshot_and_reset(),
        QUEUE_SUBMITS.snapshot_and_reset(),
    )
}

/// Everything the wgpu driver can fail with.
#[derive(Debug, thiserror::Error)]
pub enum WgpuError {
    #[error("wgpu needs {requested} bytes for `{field}`, exceeding {limit}")]
    ResourceLimit {
        field: &'static str,
        requested: u64,
        limit: u64,
    },
    #[error("wgpu overflowed tensor payload accounting")]
    ResourceOverflow,
    #[error("input contract changed for node {node}: {reason}")]
    InputContractChanged { node: NodeId, reason: &'static str },
    #[error("no wgpu adapter available on this host")]
    NoAdapter,
    #[error("wgpu device request failed: {0}")]
    NoDevice(String),
    #[error("wgpu driver error: {0}")]
    Driver(String),
    /// The codec has no WGSL unpack body — see the module doc for the set
    /// that does.
    #[error(
        "node {node} is bound to a {codec} block, which the wgsl emitter has no unpack kernel for"
    )]
    UnsupportedBlock { node: NodeId, codec: &'static str },
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error(transparent)]
    Emit(#[from] EmitError),
    /// A fused kernel's `var<storage, ...>` binding count exceeds what this
    /// device actually supports (`wgpu::Limits::max_storage_buffers_per_shader_stage`,
    /// now requested at the adapter's real ceiling in `acquire_device` --
    /// see that function's doc). Caught here, before `pipeline_for` calls
    /// `create_compute_pipeline`, because `wgpu-core` validates that call
    /// with no error scope around it: an unchecked over-limit pipeline is an
    /// uncaught panic, not a `Result::Err` (the finding
    /// `training_step_parity.rs` named against the pre-fix driver).
    #[error(
        "node {node} needs {needed} storage buffer bindings but this device supports at most {limit} per shader stage"
    )]
    TooManyStorageBuffers {
        node: NodeId,
        needed: u32,
        limit: u32,
    },
}

/// Hardware facts discovered without constructing a model plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgpuDeviceInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub max_buffer_size: u64,
    pub max_storage_buffer_binding_size: u64,
}

static INSTANCE: OnceLock<wgpu::Instance> = OnceLock::new();

// process-wide: each Instance::new makes the vulkan loader dlopen the ICD, which takes static TLS that dlclose never returns
fn shared_instance() -> wgpu::Instance {
    INSTANCE
        .get_or_init(|| wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle()))
        .clone()
}

/// Probe the adapter selected by the same high-performance policy as the
/// serving driver. This keeps hardware availability measurable independently
/// of graph shape, checkpoint format, or shader compilation.
pub fn probe() -> Result<WgpuDeviceInfo, WgpuError> {
    let instance = shared_instance();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .map_err(|_| WgpuError::NoAdapter)?;
    let info = adapter.get_info();
    let limits = adapter.limits();
    Ok(WgpuDeviceInfo {
        name: info.name,
        backend: alloc::format!("{:?}", info.backend),
        device_type: alloc::format!("{:?}", info.device_type),
        max_buffer_size: limits.max_buffer_size,
        max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size as u64,
    })
}

/// A resolved, reusable program bound to one live `wgpu` device — the
/// counterpart of [`crate::metal::Plan`]. Owns its device/queue rather than
/// reaching for a thread-local cache: `wgpu::Device`/`wgpu::Queue` are
/// `Send + Sync` (unlike an `objc2` `Retained<_>`), so there is no
/// correctness reason to hide them behind thread-local state, and owning
/// them here is what lets [`plan`] be the one place `pollster::block_on`
/// pays for adapter/device acquisition (see the module doc).
pub struct WgpuPlan {
    resource_rows: Vec<(&'static str, NodeId, usize, u64)>,
    device_identity: String,
    constraints: ResourceConstraints,
    block_contract: Vec<(&'static str, usize)>,
    configured: bool,
    device: wgpu::Device,
    queue: wgpu::Queue,
    program: Vec<Op>,
    shapes: Shapes,
    resolved: Vec<BoundOp>,
    effective_outputs: Vec<NodeId>,
    block_nodes: Vec<NodeId>,
    /// Compiled pipelines keyed by [`WgslKernel::entry`] (already a
    /// structural fingerprint, see that field's own doc) — populated lazily
    /// on first dispatch of each distinct kernel shape, reused across every
    /// later [`execute_plan`] call on this plan.
    pipelines: BTreeMap<String, wgpu::ComputePipeline>,
    /// Device-resident input/output buffers reused across execute calls.
    /// Buffers are replaced only when a shape or packed byte length changes.
    input_buffers: BTreeMap<NodeId, wgpu::Buffer>,
    output_buffers: BTreeMap<NodeId, wgpu::Buffer>,
    buffer_allocations: u64,
    /// What [`acquire_device`] found this adapter/device pair actually
    /// supports — threaded into every [`emit_wgsl`] call so a `Float16` node
    /// renders through `enable f16;` exactly when the device can run it, and
    /// fails with a named [`EmitError::UnsupportedDType`] otherwise (see
    /// `crate::wgsl`'s own "f16 compute" doc for why this is never a silent
    /// `f32` fallback).
    caps: WgslCaps,
    /// Which packed format each block-bound node's bytes are, read once at plan time from the
    /// blocks the caller planned against ([`LeafFormats::from_blocks`]); bind stamps it on every
    /// operand, so [`emit_wgsl`] reads it off the op. Kept for the upload size checks.
    leaf_formats: LeafFormats,
}

/// What the wgpu renderer executes: the unfused algebra, since `crate::wgsl::emit_wgsl`
/// returns `UnsupportedOpKind` for every fused kind (`wgsl.rs:232-279`). Composes
/// [`Executes::BASE`], the value `crate::cuda::executes` and `crate::metal::executes` extend.
/// `crate::bind_plan::bind_plan` binds with it, so no form-gated fusion runs.
#[must_use]
pub fn executes() -> Executes {
    Executes::BASE
}

/// [`executes`] with the reduce facts of an acquired device: the tree width the adapter
/// confirmed and whether reductions are forced serial. The serial-window thresholds are
/// zero, so only the tree width and the force flag gate a fold.
#[must_use]
pub fn executes_for_caps(caps: &WgslCaps) -> Executes {
    let (rows, word) = hardware_facts_for(*caps);
    executes()
        .with_hardware_rows(rows)
        .with_word_layout(word)
        .with_reduce(ReduceLimits {
            tree_width: caps.subgroup_size,
            min_fold_len: 0,
            serial_below_len: 0,
            serial_min_outputs: 0,
            serial_only: caps.force_serial_reductions,
            static_fold_unroll_below: None,
            cooperative_unroll: None,
        })
        .with_wave_width(caps.subgroup_size)
}

fn block_node_ids(program: &[Op]) -> Vec<NodeId> {
    program
        .iter()
        .enumerate()
        .filter(|(_, expr)| matches!(expr, Op::Input { .. }))
        .map(|(position, _)| NodeId(position as u32))
        .collect()
}

fn element_count(shape: &[u64]) -> usize {
    shape.iter().product::<u64>() as usize
}

/// The raw packed bytes underneath any non-`Float32` [`QuantizedBlock`]
/// variant — every one of them wraps a `&[u8]` (see that type's own doc), so
/// this is a match, not a computation.
///
/// # Errors
/// [`EmitError::RenderKindMismatch`] if `block` is [`QuantizedBlock::Float32`]
/// — every caller here already branched on that case first, so this fires
/// only if that upstream guarantee itself broke.
fn packed_block_bytes_slice<'a>(
    node: NodeId,
    block: &QuantizedBlock<'a>,
) -> Result<&'a [u8], EmitError> {
    match block {
        // Every `Packed` variant wraps a `&[u8]` regardless of which codec
        // tags it (this function's own doc) -- the codec only matters to the
        // caller decoding those bytes, never to extracting the slice.
        QuantizedBlock::Packed { bytes, .. } => Ok(bytes),
        QuantizedBlock::PackedStrided { .. } => Err(EmitError::RenderKindMismatch {
            node,
            expected: "a contiguous packed block",
            found: "packed strided",
        }),
        QuantizedBlock::Int32(_) => Err(EmitError::RenderKindMismatch {
            node,
            expected: "a packed (non-float32) block",
            found: "int32",
        }),
        QuantizedBlock::Float32(_) => Err(EmitError::RenderKindMismatch {
            node,
            expected: "a packed (non-float32) block",
            found: "float32",
        }),
    }
}

/// The exact packed byte length `elements` elements of `codec` occupy —
/// the format block bytes over its block elements,
/// rounded up to a whole block: a partial trailing block is never legal
/// GGUF, so `div_ceil` (not plain division) is what makes an off-by-one
/// undersized upload a hard [`TensorError::InputSizeMismatch`] instead of a
/// kernel silently reading past the buffer's end.
fn packed_expected_bytes(codec: Codec, elements: usize) -> usize {
    elements.div_ceil(usize::from(codec.packed_elements())) * usize::from(codec.packed_bytes())
}

fn block_codec_name(block: &QuantizedBlock<'_>) -> &'static str {
    match block {
        QuantizedBlock::Float32(_) => "float32",
        QuantizedBlock::Int32(_) => "int32",
        QuantizedBlock::PackedStrided { .. } => "packed_strided",
        QuantizedBlock::Packed { codec, .. } => codec.name().unwrap_or("packed"),
    }
}

/// Acquires one adapter/device/queue triple, blocking only here (see the
/// module doc's "async edge" section). `request_adapter` prefers a
/// high-performance (discrete GPU) adapter, matching what a compute-bound
/// caller wants. On arm64 macOS that resolves to `wgpu`'s Metal backend, the
/// same physical device `crate::metal` drives directly; on a Linux host it
/// resolves to Vulkan (the RTX 2070 this crate's `wgpu_parity` suite runs
/// against).
#[cfg(test)]
fn acquire_device() -> Result<(wgpu::Device, wgpu::Queue, WgslCaps, String), WgpuError> {
    let (adapter, caps) = probe_adapter()?;
    let (device, queue, identity) = open_device(&adapter)?;
    Ok((device, queue, caps, identity))
}

// request every capability the adapter actually offers that `emit_wgsl`
// knows how to use — requesting an unsupported feature is a hard error
// at `request_device`, so this is gated on `adapter.features()` first,
// never requested blind.
fn requested_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features() & (wgpu::Features::SHADER_F16 | wgpu::Features::SUBGROUP)
}

/// Opens the one device a plan owns, from the adapter `probe_adapter` selected.
fn open_device(adapter: &wgpu::Adapter) -> Result<(wgpu::Device, wgpu::Queue, String), WgpuError> {
    counter!(DEVICE_ACQUISITIONS, 1);
    let requested_features = requested_features(adapter);
    let adapter_info = adapter.get_info();
    // this driver owns its device exclusively (see the struct doc's "no
    // thread-local cache" stance) and never shares it with a swapchain, so
    // there is no competing consumer to protect from an over-large request --
    // `wgpu::Limits::default()` is the cross-vendor PORTABLE floor (caps
    // `max_storage_buffers_per_shader_stage` at 8), not this adapter's real
    // ceiling, and asking for less than the adapter offers is what turned a
    // 13-storage-buffer fused backward+Adam kernel into an uncaught
    // validation panic. Requesting `adapter.limits()` outright (wgpu 30's
    // documented way to ask for "everything this adapter supports") is
    // strictly `using_resolution`-equivalent-or-better here: that helper only
    // widens the three texture-dimension fields, never storage/buffer caps.
    let adapter_limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("omega-wgpu-plan"),
        required_features: requested_features,
        required_limits: adapter_limits.clone(),
        ..Default::default()
    }))
    .map_err(|error| WgpuError::NoDevice(error.to_string()))?;
    Ok((
        device,
        queue,
        format!(
            "{}:{:?}:{:?}",
            adapter_info.name, adapter_info.backend, adapter_info.device_type
        ),
    ))
}

/// Selects the adapter and derives the device facts before any device exists, so bind
/// and lower take them as data. The caps come from the feature set `open_device`
/// requests; wgpu-core stores `desc.required_features` as the device's features
/// (`wgpu-core-30.0.1/src/device/resource.rs:554`), filtered only under
/// `STRICT_WEBGPU_COMPLIANCE` (`instance.rs:1384`), which `shared_instance` never sets.
pub(crate) fn probe_adapter() -> Result<(wgpu::Adapter, WgslCaps), WgpuError> {
    let instance = shared_instance();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .map_err(|_| WgpuError::NoAdapter)?;
    let features = requested_features(&adapter);
    let adapter_info = adapter.get_info();
    // a fixed, NONZERO subgroup width is required to bake `@workgroup_size`
    // to it (see `crate::wgsl::WgslCaps::subgroup_size`'s own doc) -- a
    // heterogeneous adapter (min != max) never takes the cooperative path,
    // it stays on the portable serial fold. `0` is also rejected even when
    // reported as "fixed" (min == max == 0): a paravirtualized adapter that
    // does not populate subgroup sizing at all would otherwise bake
    // `@workgroup_size(0)`, which every backend's shader validator rejects
    // outright -- that is a hard compile failure, not a named skip, so it is
    // caught here instead of being handed to the emitter.
    let subgroup_size = (features.contains(wgpu::Features::SUBGROUP)
        && adapter_info.subgroup_min_size == adapter_info.subgroup_max_size
        && adapter_info.subgroup_min_size > 0)
        .then_some(adapter_info.subgroup_min_size);
    let caps = WgslCaps {
        shader_f16: features.contains(wgpu::Features::SHADER_F16),
        subgroup_size,
        force_serial_reductions: std::env::var_os("PROXIMA_WGPU_SERIAL_REDUCE").is_some(),
    };
    Ok((adapter, caps))
}

/// Resolves a program into a reusable [`WgpuPlan`], acquiring a device.
/// `blocks` decides each block-bound node's packed codec (stamped
/// on the bound operand by `LeafFormats::from_blocks`) — the same positional shape `crate::metal::plan`
/// takes, not just a shape-inference input.
///
/// # Errors
/// Propagates inference/binding failures and device acquisition failures.
pub fn plan(
    program: &[Op],
    symbols: &[u64],
    blocks: &[QuantizedBlock<'_>],
    outputs: &[NodeId],
) -> Result<WgpuPlan, WgpuError> {
    plan_with_policy(program, symbols, blocks, outputs, NumericPolicy::default())
}

/// Resolves a program into a WGPU plan with explicit numerical permissions.
pub fn plan_with_policy(
    program: &[Op],
    symbols: &[u64],
    blocks: &[QuantizedBlock<'_>],
    outputs: &[NodeId],
    numeric_policy: NumericPolicy,
) -> Result<WgpuPlan, WgpuError> {
    crate::backend::plan_wgpu_blocks(program, symbols, blocks, outputs, numeric_policy, None)
}

// ROW 327 (mirrors `crate::metal::prepare`'s own fix): `block_nodes[i]`
// is the ONLY node `blocks[i]` may be attributed to -- this crate's
// positional contract, identical to `crate::metal::execute`'s own doc.
// Validating that pairing BEFORE the bind stamps each block's format
// (`LeafFormats::from_blocks`) is what stops a caller's node/block order
// mismatch from surfacing as an unrelated downstream rejection
// (`WgpuError::UnsupportedBlock` naming the wrong node) instead of the
// precise, node-carrying `InputCountMismatch`/`InputSizeMismatch`.
pub(crate) fn check_block_contract(
    program: &[Op],
    blocks: &[QuantizedBlock<'_>],
    shapes: &Shapes,
) -> Result<(), WgpuError> {
    let block_nodes = block_node_ids(program);
    if blocks.len() != block_nodes.len() {
        return Err(TensorError::InputCountMismatch {
            expected: block_nodes.len(),
            found: blocks.len(),
        }
        .into());
    }
    for (node, block) in block_nodes.iter().zip(blocks.iter()) {
        let expected = usize::try_from(checked_elements(shapes.of(*node))?)
            .map_err(|_| WgpuError::ResourceOverflow)?;
        let found = block.element_count()?;
        if found != expected {
            return Err(TensorError::InputSizeMismatch {
                node: *node,
                expected,
                found,
            }
            .into());
        }
    }
    Ok(())
}

pub(crate) fn plan_lowered(
    program: &[Op],
    blocks: &[QuantizedBlock<'_>],
    config: Option<&RuntimeConfig>,
    adapter: &wgpu::Adapter,
    caps: WgslCaps,
    (bound, shapes, effective_outputs, leaf_formats): (Bound, Shapes, Vec<NodeId>, LeafFormats),
) -> Result<WgpuPlan, WgpuError> {
    let resolved = bound.resolved;
    let block_nodes = block_node_ids(program);
    let (device, queue, device_identity) = open_device(adapter)?;
    let mut plan = WgpuPlan {
        resource_rows: Vec::new(),
        device_identity,
        constraints: config.map_or_else(ResourceConstraints::default, |value| {
            value.constraints.clone()
        }),
        block_contract: blocks
            .iter()
            .map(|block| Ok((block_codec_name(block), block.element_count()?)))
            .collect::<Result<Vec<_>, TensorError>>()?,
        configured: config.is_some(),
        device,
        queue,
        program: program.to_vec(),
        shapes,
        resolved,
        effective_outputs,
        block_nodes,
        pipelines: BTreeMap::new(),
        input_buffers: BTreeMap::new(),
        output_buffers: BTreeMap::new(),
        buffer_allocations: 0,
        caps,
        leaf_formats,
    };
    if config.is_some() {
        plan.validate_resources()?;
        for bound in &plan.resolved {
            let kernel = emit_wgsl(bound, plan.caps)?;
            let needed = kernel.bindings.len() as u32;
            let limit = plan.device.limits().max_storage_buffers_per_shader_stage;
            if needed > limit {
                return Err(WgpuError::TooManyStorageBuffers {
                    node: bound.node,
                    needed,
                    limit,
                });
            }
            pipeline_for(&plan.device, &mut plan.pipelines, &kernel);
        }
    }
    Ok(plan)
}

/// Plan with explicit fusion permission and checked physical payload ceilings.
///
/// Composes [`plan_named_with_policy`]'s name resolution with the
/// [`RuntimeConfig`] fusion, numeric and [`ResourceConstraints`] fields;
/// [`crate::backend::plan_named_with_config`] is the selection entry point
/// that reaches this for a wgpu candidate.
///
/// # Errors
/// Propagates planning failures, and [`WgpuError::ResourceLimit`] when the
/// conservative reservation exceeds a configured ceiling.
pub fn plan_named_with_config(
    config: &RuntimeConfig,
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'_>)],
    outputs: &[NodeId],
) -> Result<WgpuPlan, WgpuError> {
    let blocks = resolve_named_blocks(program, named)?;
    crate::backend::plan_wgpu_configured(config, program, symbols, &blocks, outputs)
}

/// [`plan`] against a name-keyed block set.
///
/// # Errors
/// Propagates name resolution and planning failures.
pub fn plan_named(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'_>)],
    outputs: &[NodeId],
) -> Result<WgpuPlan, WgpuError> {
    plan_named_with_policy(program, symbols, named, outputs, NumericPolicy::default())
}

/// Resolves a name-keyed block set with explicit numerical permissions.
pub fn plan_named_with_policy(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'_>)],
    outputs: &[NodeId],
    numeric_policy: NumericPolicy,
) -> Result<WgpuPlan, WgpuError> {
    let blocks = resolve_named_blocks(program, named)?;
    plan_with_policy(program, symbols, &blocks, outputs, numeric_policy)
}

impl WgpuPlan {
    /// Conservative simultaneous owned host and device payload, then largest buffer.
    ///
    /// # Errors
    /// [`WgpuError::ResourceOverflow`] when any byte total exceeds `u64`.
    pub fn scoped_reservation(&self) -> Result<(u64, u64, u64), WgpuError> {
        let mut total = 0_u64;
        let mut largest = 0_u64;
        let mut add = |bytes: u64| -> Result<(), WgpuError> {
            total = crate::backend::checked_resource_sum([total, bytes])
                .ok_or(WgpuError::ResourceOverflow)?;
            largest = largest.max(bytes);
            Ok(())
        };
        for node in &self.block_nodes {
            let elements = checked_elements(self.shapes.of(*node))?;
            let requested = if let Some(codec) = self.leaf_formats.get(*node) {
                elements
                    .div_ceil(u64::from(codec.packed_elements()))
                    .checked_mul(u64::from(codec.packed_bytes()))
                    .ok_or(WgpuError::ResourceOverflow)?
            } else {
                checked_f32_bytes(elements)?
            };
            let requested = requested
                .max(4)
                .checked_add(3)
                .ok_or(WgpuError::ResourceOverflow)?
                / 4
                * 4;
            match self.input_buffers.get(node) {
                Some(buffer) => {
                    add(buffer.size())?;
                    if buffer.size() < requested {
                        add(requested)?;
                    }
                }
                None => add(requested)?,
            }
            if self.configured {
                add(requested)?;
            }
        }
        let mut fault_host_bytes = 0_u64;
        let mut uniform_host_bytes = 0_u64;
        for bound in &self.resolved {
            let requested =
                checked_f32_bytes(checked_elements(self.shapes.of(bound.node))?)?.max(4);
            match self.output_buffers.get(&bound.node) {
                Some(buffer) => {
                    add(buffer.size())?;
                    if buffer.size() < requested {
                        add(requested)?;
                    }
                }
                None => add(requested)?,
            }
            let uniform_bytes = (pack_uniforms(bound)?.len() as u64).max(4);
            uniform_host_bytes = uniform_host_bytes.max(uniform_bytes);
            add(uniform_bytes)?;
            if self.configured {
                add(uniform_bytes)?;
            }
            let gathers = gather_count(bound) as u64;
            if gathers != 0 {
                let fault = gathers.checked_mul(4).ok_or(WgpuError::ResourceOverflow)?;
                add(fault)?;
                add(fault)?;
                if self.configured {
                    add(fault)?;
                }
                fault_host_bytes =
                    fault_host_bytes.max(fault.checked_mul(2).ok_or(WgpuError::ResourceOverflow)?);
            }
        }
        let mut output_host_bytes = 0_u64;
        let mut largest_readback = 0_u64;
        for node in &self.effective_outputs {
            let bytes = checked_f32_bytes(checked_elements(self.shapes.of(*node))?)?;
            add(bytes)?;
            output_host_bytes = output_host_bytes
                .checked_add(bytes)
                .ok_or(WgpuError::ResourceOverflow)?;
            largest_readback = largest_readback.max(bytes);
        }
        let host = output_host_bytes
            .checked_add(largest_readback.max(fault_host_bytes))
            .ok_or(WgpuError::ResourceOverflow)?
            .max(uniform_host_bytes);
        Ok((host, total, largest))
    }

    /// Actual buffer capacities from the last configured execution. Identities
    /// are census ordinals assigned using `Buffer` equality within that execution;
    /// aliases share an ordinal. The rows retain no device buffers.
    #[must_use]
    pub fn scoped_resource_rows(&self) -> &[(&'static str, NodeId, usize, u64)] {
        &self.resource_rows
    }

    fn validate_resources(&self) -> Result<(), WgpuError> {
        let (host, total, largest) = self.scoped_reservation()?;
        for (field, requested, limit) in [
            (
                "max_host_tensor_bytes",
                host,
                self.constraints.max_host_tensor_bytes,
            ),
            (
                "max_device_buffer_bytes",
                total,
                self.constraints.max_device_buffer_bytes,
            ),
            (
                "max_single_device_buffer_bytes",
                largest,
                self.constraints.max_single_device_buffer_bytes,
            ),
        ] {
            if let Some(limit) = limit
                && requested > limit
            {
                return Err(WgpuError::ResourceLimit {
                    field,
                    requested,
                    limit,
                });
            }
        }
        let limits = self.device.limits();
        let hardware_limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        if largest > hardware_limit {
            return Err(WgpuError::ResourceLimit {
                field: "hardware_max_buffer_size",
                requested: largest,
                limit: hardware_limit,
            });
        }
        Ok(())
    }

    /// Entry name and rendered WGSL source of every resolved operation.
    ///
    /// # Errors
    /// Propagates WGSL emit failures.
    pub fn kernel_identities(&self) -> Result<Vec<String>, WgpuError> {
        self.resolved
            .iter()
            .map(|bound| {
                let kernel = emit_wgsl(bound, self.caps)?;
                Ok(format!("{}\n{}", kernel.entry, kernel.source))
            })
            .collect()
    }

    #[must_use]
    pub fn resolved_op_count(&self) -> usize {
        self.resolved.len()
    }

    #[must_use]
    pub fn device_identity(&self) -> &str {
        &self.device_identity
    }

    /// The capabilities [`plan`] found this plan's acquired device actually
    /// supports — a diagnostic accessor for a caller (or a parity test) that
    /// wants to know, before or after a run, whether a `Keep::Reduce` fold
    /// took `crate::wgsl::reduce_is_cooperative`'s subgroup path or the
    /// portable serial fold.
    #[must_use]
    pub fn caps(&self) -> WgslCaps {
        self.caps
    }

    /// The acquired device's actual resource limits — a diagnostic accessor
    /// for a caller (or a parity test) that wants to know, BEFORE
    /// dispatching, whether a program's largest buffer fits this adapter's
    /// `max_buffer_size`/`max_storage_buffer_binding_size` rather than
    /// discovering a paravirtualized/constrained adapter's ceiling only as a
    /// device-lost failure mid-run.
    #[must_use]
    pub fn limits(&self) -> wgpu::Limits {
        self.device.limits()
    }

    /// Number of GPU buffer creations performed by this plan.
    #[must_use]
    pub fn buffer_allocations(&self) -> u64 {
        self.buffer_allocations
    }
}

fn checked_elements(extents: &[u64]) -> Result<u64, WgpuError> {
    extents.iter().try_fold(1_u64, |count, extent| {
        count
            .checked_mul(*extent)
            .ok_or(WgpuError::ResourceOverflow)
    })
}

fn checked_f32_bytes(elements: u64) -> Result<u64, WgpuError> {
    elements
        .checked_mul(size_of::<f32>() as u64)
        .ok_or(WgpuError::ResourceOverflow)
}

fn shader_module(device: &wgpu::Device, kernel: &WgslKernel) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(kernel.entry.as_str()),
        source: wgpu::ShaderSource::Wgsl(kernel.source.as_str().into()),
    })
}

fn pipeline_for<'plan>(
    device: &wgpu::Device,
    pipelines: &'plan mut BTreeMap<String, wgpu::ComputePipeline>,
    kernel: &WgslKernel,
) -> &'plan wgpu::ComputePipeline {
    if pipelines.contains_key(&kernel.entry) {
        counter!(PIPELINE_HITS, 1);
    } else {
        counter!(PIPELINE_MISSES, 1);
    }
    pipelines.entry(kernel.entry.clone()).or_insert_with(|| {
        let started = Instant::now();
        let module = shader_module(device, kernel);
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(kernel.entry.as_str()),
            layout: None,
            module: &module,
            entry_point: Some(kernel.entry.as_str()),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        crate::backend::record_pipeline_compile(started.elapsed().as_nanos() as u64);
        pipeline
    })
}

fn push_i32(bytes: &mut Vec<u8>, value: i32) {
    bytes.extend_from_slice(&value.to_ne_bytes());
}

fn push_i32_row(bytes: &mut Vec<u8>, values: &[i64], width: usize) {
    for slot in 0..width {
        push_i32(bytes, values.get(slot).copied().unwrap_or(0) as i32);
    }
}

/// Appends the four gather arrays [`crate::wgsl`]'s `push_gather_uniform_fields`
/// declares last, in the same operand order [`crate::msl::gather_slots`]
/// numbers — mirrors `crate::metal::push_gather_uniforms`, narrowed to `i32`.
/// A no-op when `bound` gathers nothing, matching that field-emission's own
/// empty-array early exit.
fn push_gather_uniforms(bytes: &mut Vec<u8>, bound: &BoundOp, rank_len: usize) {
    let ordered: Vec<&Lookup> = bound
        .operands()
        .iter()
        .filter_map(|(_, _, gather, _)| gather.as_ref())
        .collect();
    if ordered.is_empty() {
        return;
    }
    for gather in &ordered {
        push_i32(bytes, gather.index_layout.base as i32);
    }
    for gather in &ordered {
        push_i32_row(bytes, &gather.index_layout.strides, rank_len);
    }
    for gather in &ordered {
        push_i32(bytes, gather.element_stride as i32);
    }
    for gather in &ordered {
        push_i32(bytes, gather.extent as i32);
    }
}

/// Appends the `packed_row_count`/`packed_contraction_width` arrays
/// `crate::wgsl::push_packed_row_uniform_fields` declares, one `i32` pair
/// per operand — the runtime data
/// `crate::wgsl::push_packed_physical_offset`'s emitted formula reads back
/// per dispatch (see `crate::wgsl::packed_row_shape`'s own doc for why this
/// data belongs in the uniform buffer, not baked into the WGSL text: two
/// structurally-identical nodes with different actual head counts, e.g.
/// Q's and K's own GQA projection reduces, share one compiled pipeline via
/// `entry_name`'s cache key, so anything that differs between them must
/// travel as uniform data the same way `operand_strides` already does).
/// `contraction_axes` resolves every axis this operand is actually
/// contracted along for `bound`'s own shape (the reduce's own reduction
/// axes, or the axes a plain elementwise product's two operands share) --
/// an empty set for a non-packed operand, or one `packed_row_shape` finds
/// nothing to convert at, both correctly encoded as the `(1, 1)` identity
/// pair. A no-op (writes nothing) when NO operand is packed, mirroring
/// `push_packed_row_uniform_fields`'s own conditional declaration.
fn push_packed_row_uniforms(
    bytes: &mut Vec<u8>,
    bound: &BoundOp,
    contraction_axes: impl Fn(usize) -> Vec<u16>,
) {
    let quantized = bound.operand_formats().collect::<Vec<_>>();
    if !quantized.iter().any(Option::is_some) {
        return;
    }
    let shapes: Vec<(i64, i64)> = (0..bound.operands().len())
        .map(|index| {
            if quantized[index].is_none() {
                return (1, 1);
            }
            crate::wgsl::packed_row_shape(bound, index, &contraction_axes(index))
        })
        .collect();
    for (row_count, _) in &shapes {
        push_i32(bytes, *row_count as i32);
    }
    for (_, contraction_width) in &shapes {
        push_i32(bytes, *contraction_width as i32);
    }
}

/// Mirrors `crate::metal::pack_elementwise_uniforms`, narrowed to `i32` (see
/// `crate::wgsl`'s own doc on why WGSL fields are `i32` rather than `long`)
/// and with no gather fields (v1 has no gather).
fn pack_elementwise_uniforms(bound: &BoundOp) -> Vec<u8> {
    let rank_len = bound.extents.len().max(1);
    let extents: Vec<i64> = bound.extents.iter().map(|extent| *extent as i64).collect();
    let mut bytes = Vec::new();
    push_i32(&mut bytes, extents.iter().product::<i64>() as i32);
    push_i32_row(&mut bytes, &extents, rank_len);
    for (_, layout, _, _) in bound.operands() {
        push_i32(&mut bytes, layout.base as i32);
    }
    for (_, layout, _, _) in bound.operands() {
        push_i32_row(&mut bytes, &layout.strides, rank_len);
    }
    push_packed_row_uniforms(&mut bytes, bound, |index| {
        crate::wgsl::packed_contraction_axes_elementwise(bound, index)
    });
    push_gather_uniforms(&mut bytes, bound, rank_len);
    bytes
}

fn pack_reduce_uniforms(bound: &BoundOp) -> Result<Vec<u8>, EmitError> {
    let BoundOpKind::Reduce {
        output_axes,
        out_layout,
        epilogue_operands,
        epilogue_broadcast_axes,
        ..
    } = &bound.kind
    else {
        return Err(EmitError::RenderKindMismatch {
            node: bound.node,
            expected: "keep::reduce fold",
            found: bound.kind.name(),
        });
    };
    let rank_len = bound.extents.len().max(1);
    let is_broadcast_epilogue = !epilogue_broadcast_axes.is_empty();
    let uniform_output_axes: Vec<u16> = if is_broadcast_epilogue {
        (0..bound.extents.len() as u16).collect()
    } else {
        output_axes.to_vec()
    };
    let output_rank_len = uniform_output_axes.len().max(1);
    let reduce_axes = reduction_dims(bound, output_axes);
    let reduce_rank_len = reduce_axes.len().max(1);

    let output_extents: Vec<i64> = uniform_output_axes
        .iter()
        .map(|axis| bound.extents[*axis as usize] as i64)
        .collect();
    let reduction_extents: Vec<i64> = reduce_axes
        .iter()
        .map(|axis| bound.extents[*axis as usize] as i64)
        .collect();

    let mut bytes = Vec::new();
    push_i32(&mut bytes, output_extents.iter().product::<i64>() as i32);
    push_i32(&mut bytes, reduction_extents.iter().product::<i64>() as i32);
    push_i32_row(&mut bytes, &output_extents, output_rank_len);
    push_i32_row(&mut bytes, &reduction_extents, reduce_rank_len);
    for (_, layout, _, _) in bound.operands() {
        push_i32(&mut bytes, layout.base as i32);
    }
    for (_, layout, _, _) in bound.operands() {
        push_i32_row(&mut bytes, &layout.strides, rank_len);
    }
    push_packed_row_uniforms(&mut bytes, bound, |_index| reduce_axes.clone());
    push_i32(&mut bytes, out_layout.base as i32);
    if is_broadcast_epilogue {
        let mut strides = vec![1i64; rank_len];
        for index in (0..bound.extents.len().saturating_sub(1)).rev() {
            strides[index] = strides[index + 1] * bound.extents[index + 1] as i64;
        }
        push_i32_row(&mut bytes, &strides, rank_len);
    } else {
        push_i32_row(&mut bytes, &out_layout.strides, rank_len);
    }
    // `crate::wgsl::render_reduce`/`render_reduce_cooperative`'s own
    // `Uniforms` struct declares these fields ONLY when `epilogue_operands`
    // is non-empty (byte-identical to before epilogue fusion existed
    // otherwise), so this must stay conditional on the exact same test --
    // mirrors `crate::metal::pack_reduce_uniforms`'s own epilogue block.
    if !epilogue_operands.is_empty() {
        for (_, layout, _, _) in epilogue_operands {
            push_i32(&mut bytes, layout.base as i32);
        }
        for (_, layout, _, _) in epilogue_operands {
            push_i32_row(&mut bytes, &layout.strides, output_rank_len);
        }
    }
    push_gather_uniforms(&mut bytes, bound, rank_len);
    Ok(bytes)
}

fn pack_scan_uniforms(bound: &BoundOp) -> Result<Vec<u8>, EmitError> {
    let BoundOpKind::Reduce { out_layout, .. } = &bound.kind else {
        return Err(EmitError::RenderKindMismatch {
            node: bound.node,
            expected: "keep::scan fold",
            found: bound.kind.name(),
        });
    };
    let rank = bound.extents.len();
    let rank_len = rank.max(1);
    let outer_rank = rank.saturating_sub(1);
    let outer_rank_len = outer_rank.max(1);

    let outer_extents: Vec<i64> = bound.extents[..outer_rank]
        .iter()
        .map(|extent| *extent as i64)
        .collect();
    let inner_len = bound.extents.last().copied().unwrap_or(1) as i64;

    let mut bytes = Vec::new();
    push_i32(&mut bytes, outer_extents.iter().product::<i64>() as i32);
    push_i32(&mut bytes, inner_len as i32);
    push_i32_row(&mut bytes, &outer_extents, outer_rank_len);
    for (_, layout, _, _) in bound.operands() {
        push_i32(&mut bytes, layout.base as i32);
    }
    for (_, layout, _, _) in bound.operands() {
        push_i32_row(&mut bytes, &layout.strides, rank_len);
    }
    push_i32(&mut bytes, out_layout.base as i32);
    push_i32_row(&mut bytes, &out_layout.strides, rank_len);
    Ok(bytes)
}

/// Mirrors `crate::metal::pack_leaf_uniforms`, narrowed to `i32` the same
/// way [`pack_elementwise_uniforms`] is: `render_iota`/`render_constant`
/// both declare `struct Uniforms { total_elements: i32 }` and gate every
/// thread on `gid >= u.total_elements` — an empty uniform buffer reads as
/// zero (wgpu zero-fills unwritten buffer contents), so every thread would
/// see `total_elements == 0` and return before writing anything.
fn pack_leaf_uniforms(bound: &BoundOp) -> Vec<u8> {
    let total: i64 = bound.extents.iter().map(|extent| *extent as i64).product();
    let mut bytes = Vec::new();
    push_i32(&mut bytes, total as i32);
    bytes
}

fn pack_uniforms(bound: &BoundOp) -> Result<Vec<u8>, EmitError> {
    match &bound.kind {
        BoundOpKind::Elementwise { .. } => Ok(pack_elementwise_uniforms(bound)),
        BoundOpKind::Reduce {
            keep: Keep::Reduce, ..
        } => pack_reduce_uniforms(bound),
        BoundOpKind::Reduce {
            keep: Keep::Scan, ..
        } => pack_scan_uniforms(bound),
        // `CachedAttention`/`GatedDeltaNet`/`RoundBatchedReduce`/
        // `CachedSoftmaxWeights` never reach this function in practice --
        // `crate::wgsl::emit_wgsl` (called before a `BoundOp` is ever
        // dispatched through this driver) already returns
        // `EmitError::UnsupportedOpKind` for each. Grouped with
        // `Iota`/`Constant` only to satisfy exhaustiveness with a harmless
        // value, never a real uniform layout.
        BoundOpKind::Iota
        | BoundOpKind::Constant { .. }
        | BoundOpKind::CachedAttention { .. }
        | BoundOpKind::GatedDeltaNet { .. }
        | BoundOpKind::MoeTopK { .. }
        | BoundOpKind::TopFractionSelect { .. }
        | BoundOpKind::RoundBatchedReduce { .. }
        | BoundOpKind::CachedSoftmaxWeights { .. }
        | BoundOpKind::BlockQuantize { .. }
        | BoundOpKind::ElementwiseTwin { .. } => Ok(pack_leaf_uniforms(bound)),
    }
}

/// WebGPU requires every buffer's size to be a multiple of 4 bytes — most
/// callers already satisfy this for free (`size_of::<f32>() * n` is always a
/// multiple of 4), but a packed codec's own block width need not be (`Q6_K`'s
/// 210-byte super-block is not), so this rounds up rather than trusting the
/// caller.
fn create_payload_buffer(
    device: &wgpu::Device,
    descriptor: &wgpu::BufferDescriptor<'_>,
) -> wgpu::Buffer {
    #[cfg(feature = "instrument")]
    PAYLOAD_ALLOCATIONS.add(1, &[]);
    device.create_buffer(descriptor)
}

fn storage_buffer(
    device: &wgpu::Device,
    label: &str,
    len_bytes: usize,
    extra: wgpu::BufferUsages,
) -> wgpu::Buffer {
    create_payload_buffer(
        device,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size: len_bytes.max(4).div_ceil(4) as u64 * 4,
            usage: wgpu::BufferUsages::STORAGE | extra,
            mapped_at_creation: false,
        },
    )
}

/// Writes `bytes` to `target`. A configured plan stages the write through an
/// owned, counted `COPY_SRC` buffer so `wgpu`'s hidden queue staging cannot
/// allocate outside the accounted payload; an unconfigured plan keeps
/// `Queue::write_buffer`.
fn upload_bytes(
    plan: &WgpuPlan,
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::Buffer,
    bytes: &[u8],
    node: NodeId,
    staging: &mut Vec<(NodeId, wgpu::Buffer)>,
) -> Result<(), WgpuError> {
    #[cfg(feature = "instrument")]
    if !bytes.is_empty() {
        PAYLOAD_UPLOADS.add(1, &[]);
    }
    if !plan.configured {
        plan.queue.write_buffer(target, 0, bytes);
        return Ok(());
    }
    if bytes.is_empty() {
        return Ok(());
    }
    let capacity = (bytes.len() as u64)
        .checked_add(3)
        .ok_or(WgpuError::ResourceOverflow)?
        / 4
        * 4;
    let upload = create_payload_buffer(
        &plan.device,
        &wgpu::BufferDescriptor {
            label: Some("omega-wgpu-upload-staging"),
            size: capacity,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        },
    );
    {
        let mut mapped = upload
            .slice(..)
            .get_mapped_range_mut()
            .map_err(|error| WgpuError::Driver(error.to_string()))?;
        mapped.slice(..bytes.len()).copy_from_slice(bytes);
    }
    upload.unmap();
    encoder.copy_buffer_to_buffer(&upload, 0, target, 0, capacity);
    staging.push((node, upload));
    Ok(())
}

/// Maps `buffer` for CPU read and copies its bytes out, blocking on exactly
/// one `poll`/`recv` pair — the shared tail [`execute_plan`]'s output and
/// fault readbacks both need, factored out so the two cannot drift on the
/// map/poll/unmap sequence.
fn map_read(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Result<Vec<u8>, WgpuError> {
    let slice = buffer.slice(..);
    let (sender, receiver) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|error| WgpuError::Driver(error.to_string()))?;
    receiver
        .recv()
        .map_err(|error| WgpuError::Driver(error.to_string()))?
        .map_err(|error| WgpuError::Driver(error.to_string()))?;
    let view = slice
        .get_mapped_range()
        .map_err(|error| WgpuError::Driver(error.to_string()))?;
    let bytes = view.to_vec();
    drop(view);
    buffer.unmap();
    Ok(bytes)
}

fn read_f32_bytes(bytes: &[u8]) -> Result<Vec<f32>, WgpuError> {
    let (chunks, remainder) = bytes.as_chunks::<{ size_of::<f32>() }>();
    if !remainder.is_empty() {
        return Err(WgpuError::Driver(format!(
            "F32 readback has {} trailing bytes",
            remainder.len()
        )));
    }
    Ok(chunks.iter().copied().map(f32::from_ne_bytes).collect())
}

fn read_u32_bytes(bytes: &[u8]) -> Result<Vec<u32>, WgpuError> {
    let (chunks, remainder) = bytes.as_chunks::<{ size_of::<u32>() }>();
    if !remainder.is_empty() {
        return Err(WgpuError::Driver(format!(
            "u32 readback has {} trailing bytes",
            remainder.len()
        )));
    }
    Ok(chunks.iter().copied().map(u32::from_ne_bytes).collect())
}

fn gpu_dtype(program: &[Op], node: NodeId) -> DType {
    program[node.0 as usize].dtype()
}

/// Splits a flat `workgroups` count into an `(x, y)` dispatch grid, each
/// axis within `max_per_dimension` -- Vulkan (and WebGPU generally) caps
/// EVERY `dispatch_workgroups` dimension there, so a large-vocab reduce
/// (`grid_threads` in `crate::wgsl` returns one flat count per output
/// element, with no axis split of its own) blows past it in `x` alone once
/// the output is wider than the limit (real device, this GPU: 65535;
/// hit at vocab_size=151936 on a real Qwen3 checkpoint's lm_head logits
/// reduce). `crate::wgsl::kernel_signature`/`cooperative_kernel_signature`
/// reconstruct the SAME flat thread index this used to hand them via
/// `global_invocation_id.x` alone, from `workgroup_id`/`num_workgroups`
/// instead -- change one side without the other and a shader silently
/// reads/writes the wrong element instead of erroring, which is why both
/// sides of this split live in the same commit.
///
/// `x = max_per_dimension` whenever `workgroups` does not already fit in
/// one axis; `y = ceil(workgroups / x)` picks up the remainder. The
/// dispatched grid can therefore cover more workgroups than requested
/// (`x * y >= workgroups`) -- every kernel already returns early past its
/// own `total`/`output_total` uniform (`crate::wgsl`'s `if (gid >=
/// u.total_elements) { return; }` and its reduce-kernel counterpart), so
/// the extra tail workgroups are inert, not a correctness gap.
fn dispatch_grid(workgroups: u32, max_per_dimension: u32) -> (u32, u32) {
    if workgroups <= max_per_dimension {
        (workgroups, 1)
    } else {
        (max_per_dimension, workgroups.div_ceil(max_per_dimension))
    }
}

/// Runs an already-resolved [`WgpuPlan`] against fresh block data — the
/// serving-loop entry point. `&mut self` because dispatch may populate
/// `pipelines` on a cache miss.
///
/// # Errors
/// Propagates block-shape mismatches, blocks whose codec has no WGSL unpack
/// kernel, and every WGSL emit/dispatch failure.
pub fn execute_plan(
    plan: &mut WgpuPlan,
    blocks: &[QuantizedBlock<'_>],
) -> Result<Evaluated, WgpuError> {
    counter!(GPU_EXEC_CALLS, 1);
    if blocks.len() != plan.block_nodes.len() {
        return Err(TensorError::InputCountMismatch {
            expected: plan.block_nodes.len(),
            found: blocks.len(),
        }
        .into());
    }
    if plan.configured {
        for ((node, block), (codec, elements)) in plan
            .block_nodes
            .iter()
            .zip(blocks)
            .zip(&plan.block_contract)
        {
            if block_codec_name(block) != *codec {
                return Err(WgpuError::InputContractChanged {
                    node: *node,
                    reason: "codec differs from the planned codec",
                });
            }
            if block.element_count()? != *elements {
                return Err(WgpuError::InputContractChanged {
                    node: *node,
                    reason: "element count differs from the planned shape",
                });
            }
        }
        plan.validate_resources()?;
    }
    for (node, block) in plan.block_nodes.iter().zip(blocks.iter()) {
        let elements = element_count(plan.shapes.of(*node));
        let (found, expected) = match block {
            QuantizedBlock::Float32(data) => (data.len(), elements),
            _ => {
                let Some(codec) = plan.leaf_formats.get(*node) else {
                    return Err(WgpuError::UnsupportedBlock {
                        node: *node,
                        codec: block_codec_name(block),
                    });
                };
                (
                    packed_block_bytes_slice(*node, block)?.len(),
                    packed_expected_bytes(codec, elements),
                )
            }
        };
        if found != expected {
            return Err(TensorError::InputSizeMismatch {
                node: *node,
                expected,
                found,
            }
            .into());
        }
    }

    let mut encoder = plan
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("omega-wgpu-encoder"),
        });
    let mut upload_staging: Vec<(NodeId, wgpu::Buffer)> = Vec::new();
    let mut device_buffers: BTreeMap<NodeId, wgpu::Buffer> = BTreeMap::new();
    for (node, block) in plan.block_nodes.iter().zip(blocks.iter()) {
        let (bytes_len, bytes) = match block {
            QuantizedBlock::Float32(data) => (
                size_of::<f32>() * data.len().max(1),
                bytemuck::cast_slice(data),
            ),
            _ => {
                let bytes = packed_block_bytes_slice(*node, block)?;
                (bytes.len(), bytes)
            }
        };
        let needs_buffer = plan
            .input_buffers
            .get(node)
            .is_none_or(|buffer| buffer.size() < bytes_len.max(4).div_ceil(4) as u64 * 4);
        if needs_buffer {
            let label = if matches!(block, QuantizedBlock::Float32(_)) {
                "omega-wgpu-input"
            } else {
                "omega-wgpu-packed-input"
            };
            plan.input_buffers.insert(
                *node,
                storage_buffer(&plan.device, label, bytes_len, wgpu::BufferUsages::COPY_DST),
            );
            plan.buffer_allocations += 1;
        }
        let buffer = plan.input_buffers.get(node).ok_or_else(|| {
            WgpuError::Driver(format!("input buffer for node {node} disappeared"))
        })?;
        upload_bytes(
            plan,
            &mut encoder,
            buffer,
            bytes,
            *node,
            &mut upload_staging,
        )?;
        counter!(BLOCK_UPLOADED_BYTES, bytes.len() as u64);
        crate::backend::record_block_copied(bytes.len() as u64);
        counter!(BLOCK_UPLOAD_CALLS, 1);
        device_buffers.insert(*node, buffer.clone());
    }

    for bound in &plan.resolved {
        // `plan.shapes` is the lowered node's logical output shape. Using it
        // here keeps allocation and readback on one source of truth; a
        // reduce's `output_axes` describes the fold mapping, not necessarily
        // every retained output axis (the embedding hidden-state root exposed
        // this as a 4-byte allocation for a logical [1, 1024] result).
        let output_len = element_count(plan.shapes.of(bound.node));
        let bytes_len = size_of::<f32>() * output_len.max(1);
        let needs_buffer = plan
            .output_buffers
            .get(&bound.node)
            .is_none_or(|buffer| buffer.size() < bytes_len.max(4).div_ceil(4) as u64 * 4);
        if needs_buffer {
            plan.output_buffers.insert(
                bound.node,
                storage_buffer(
                    &plan.device,
                    "omega-wgpu-output",
                    bytes_len,
                    wgpu::BufferUsages::COPY_SRC,
                ),
            );
            plan.buffer_allocations += 1;
        }
        let buffer = plan.output_buffers.get(&bound.node).ok_or_else(|| {
            WgpuError::Driver(format!("output buffer for node {} disappeared", bound.node))
        })?;
        device_buffers.insert(bound.node, buffer.clone());
    }

    // uniform buffers are created per dispatch (not cached) — cheap, small,
    // and the plan's device buffer table already owns every operand/output
    // buffer these dispatches bind; a `Vec` here just keeps every uniforms
    // buffer alive until `submit`, matching `wgpu`'s "buffer must outlive
    // the encoded pass that references it" contract.
    let mut uniform_buffers: Vec<wgpu::Buffer> = Vec::with_capacity(plan.resolved.len());
    // one fault buffer per dispatch that gathers -- (node, buffer, per-slot
    // extent, ordered the same way `push_gather_uniforms` numbers slots) so
    // a post-submit fault reports the right `Lookup`'s extent. Mirrors
    // `crate::metal::encode_op`'s own `pending_faults` accumulator.
    let mut pending_faults: Vec<(NodeId, wgpu::Buffer, Vec<u64>)> = Vec::new();
    let storage_buffer_limit = plan.device.limits().max_storage_buffers_per_shader_stage;
    let max_workgroups_per_dimension = plan.device.limits().max_compute_workgroups_per_dimension;
    for bound in &plan.resolved {
        let kernel = emit_wgsl(bound, plan.caps)?;
        // pre-validate against the device's real limit BEFORE
        // `pipeline_for` reaches `create_compute_pipeline` -- the binding
        // count is fully known here (every `Binding` is a `var<storage,
        // ...>`, see `crate::wgsl`'s own binding-emission doc), so this is
        // the sans-IO-shaped alternative to wrapping the pipeline call in an
        // async `push_error_scope`/`pop_error_scope` pair (see
        // [`WgpuError::TooManyStorageBuffers`]'s own doc).
        let needed_bindings = kernel.bindings.len() as u32;
        if needed_bindings > storage_buffer_limit {
            return Err(WgpuError::TooManyStorageBuffers {
                node: bound.node,
                needed: needed_bindings,
                limit: storage_buffer_limit,
            });
        }
        let uniform_bytes = pack_uniforms(bound)?;
        let uniform_buffer = create_payload_buffer(
            &plan.device,
            &wgpu::BufferDescriptor {
                label: Some("omega-wgpu-uniforms"),
                size: uniform_bytes.len().max(4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        upload_bytes(
            plan,
            &mut encoder,
            &uniform_buffer,
            &uniform_bytes,
            bound.node,
            &mut upload_staging,
        )?;

        let gathers = gather_count(bound);
        let fault_buffer = if gathers > 0 {
            let buffer = storage_buffer(
                &plan.device,
                "omega-wgpu-fault",
                size_of::<u32>() * gathers,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            );
            upload_bytes(
                plan,
                &mut encoder,
                &buffer,
                &alloc::vec![0u8; size_of::<u32>() * gathers],
                bound.node,
                &mut upload_staging,
            )?;
            Some(buffer)
        } else {
            None
        };

        let pipeline = pipeline_for(&plan.device, &mut plan.pipelines, &kernel);
        let layout = pipeline.get_bind_group_layout(0);
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = Vec::with_capacity(kernel.bindings.len());
        for (index, binding) in kernel.bindings.iter().enumerate() {
            let resource = match binding {
                Binding::Input(node) | Binding::Output(node) | Binding::Indices(node) => {
                    device_buffers
                        .get(node)
                        .ok_or_else(|| {
                            WgpuError::Driver(alloc::format!("no device buffer for node {node}"))
                        })?
                        .as_entire_binding()
                }
                Binding::Uniforms => uniform_buffer.as_entire_binding(),
                Binding::ExpertPayloads(_) | Binding::ExpertDescriptors(_) => {
                    return Err(WgpuError::Driver(
                        "wgpu driver does not support mixed expert source bindings".into(),
                    ));
                }
                Binding::Fault => fault_buffer
                    .as_ref()
                    .ok_or_else(|| {
                        WgpuError::Driver(
                            "gather kernel requested but no fault buffer allocated".into(),
                        )
                    })?
                    .as_entire_binding(),
                // `crate::msl::Binding::Scratch`'s own doc: only the Metal
                // driver's `CachedAttention` split/merge dispatch ever binds
                // this -- `emit_wgsl` never renders that op kind, so this
                // arm is unreachable in practice; kept as a loud driver
                // error, never a silent binding, in case that ever changes.
                Binding::Scratch => {
                    return Err(WgpuError::Driver(
                        "wgpu driver does not support CachedAttention's scratch binding".into(),
                    ));
                }
            };
            entries.push(wgpu::BindGroupEntry {
                binding: index as u32,
                resource,
            });
        }
        let bind_group = plan.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(kernel.entry.as_str()),
            layout: &layout,
            entries: &entries,
        });

        let workgroups = kernel
            .threads
            .div_ceil(u64::from(kernel.workgroup_size))
            .max(1) as u32;
        // Vulkan/D3D12 cap each dispatch dimension independently. Flattening
        // every workgroup into x rejects real vocab-sized projections (the
        // 151,936-token output head reaches 151,936 groups), so spill whole
        // workgroups into y. WGSL reconstructs the same linear gid using
        // `num_workgroups.x`.
        let (dispatch_x, dispatch_y) = dispatch_grid(workgroups, max_workgroups_per_dimension);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(kernel.entry.as_str()),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        if bound.launches() {
            #[cfg(feature = "instrument")]
            ENCODE_DISPATCHES.add(1, &[]);
            pass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
            counter!(DISPATCH_CALLS, 1);
        }
        drop(pass);
        uniform_buffers.push(uniform_buffer);
        if let Some(buffer) = fault_buffer {
            let extents: Vec<u64> = bound
                .operands()
                .iter()
                .filter_map(|(_, _, gather, _)| gather.as_ref().map(|lookup| lookup.extent))
                .collect();
            pending_faults.push((bound.node, buffer, extents));
        }
    }

    // readback staging buffers for every requested output, mapped after the
    // one submit/wait below — mirrors `crate::metal`'s own single
    // end-of-program wait (see the module doc).
    let mut staging: Vec<(NodeId, Option<wgpu::Buffer>)> =
        Vec::with_capacity(plan.effective_outputs.len());
    for node in &plan.effective_outputs {
        let Some(source) = device_buffers.get(node) else {
            continue;
        };
        // `source` may be a reused capacity buffer larger than this call's
        // logical tensor. Read back the tensor, not the allocation, or a
        // later smaller shape would return trailing stale values.
        let byte_len = (size_of::<f32>() * element_count(plan.shapes.of(*node))) as u64;
        if byte_len == 0 {
            staging.push((*node, None));
            continue;
        }
        if source.size() < byte_len {
            return Err(WgpuError::Driver(format!(
                "output buffer too small for node {node}: allocated {} bytes, readback requires {} bytes, shape {:?}",
                source.size(),
                byte_len,
                plan.shapes.of(*node),
            )));
        }
        let staged = create_payload_buffer(
            &plan.device,
            &wgpu::BufferDescriptor {
                label: Some("omega-wgpu-readback"),
                size: byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        encoder.copy_buffer_to_buffer(source, 0, &staged, 0, byte_len);
        staging.push((*node, Some(staged)));
    }

    let mut fault_staging: Vec<(NodeId, wgpu::Buffer, Vec<u64>)> =
        Vec::with_capacity(pending_faults.len());
    for (node, source, extents) in &pending_faults {
        let byte_len = source.size();
        let staged = create_payload_buffer(
            &plan.device,
            &wgpu::BufferDescriptor {
                label: Some("omega-wgpu-fault-readback"),
                size: byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        encoder.copy_buffer_to_buffer(source, 0, &staged, 0, byte_len);
        fault_staging.push((*node, staged, extents.clone()));
    }

    if plan.configured {
        let mut identities: BTreeMap<u64, Vec<(wgpu::Buffer, usize)>> = BTreeMap::new();
        let mut next_identity = 1;
        let mut rows = Vec::new();
        let mut record = |role, node, buffer: &wgpu::Buffer| {
            let mut hasher = DefaultHasher::new();
            buffer.hash(&mut hasher);
            let bucket = identities.entry(hasher.finish()).or_default();
            let identity = if let Some((_, identity)) =
                bucket.iter().find(|(resident, _)| resident == buffer)
            {
                *identity
            } else {
                let identity = next_identity;
                next_identity += 1;
                bucket.push((buffer.clone(), identity));
                identity
            };
            rows.push((role, node, identity, buffer.size()));
        };
        for (node, buffer) in &plan.input_buffers {
            record("input", *node, buffer);
        }
        for (node, buffer) in &plan.output_buffers {
            record("output", *node, buffer);
        }
        for (bound, buffer) in plan.resolved.iter().zip(&uniform_buffers) {
            record("uniform", bound.node, buffer);
        }
        for (node, buffer) in &upload_staging {
            record("upload", *node, buffer);
        }
        for (node, buffer) in &staging {
            if let Some(buffer) = buffer {
                record("readback", *node, buffer);
            }
        }
        for (node, buffer, _) in &pending_faults {
            record("fault", *node, buffer);
        }
        for (node, buffer, _) in &fault_staging {
            record("fault_readback", *node, buffer);
        }
        plan.resource_rows = rows;
    }
    #[cfg(feature = "instrument")]
    QUEUE_SUBMITS.add(1, &[]);
    plan.queue.submit(core::iter::once(encoder.finish()));
    plan.device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|error| WgpuError::Driver(error.to_string()))?;

    let mut results = Vec::with_capacity(staging.len());
    for (node, buffer) in &staging {
        let bytes = match buffer {
            Some(buffer) => map_read(&plan.device, buffer)?,
            None => Vec::new(),
        };
        let data = read_f32_bytes(&bytes)?;
        let shape = plan.shapes.of(*node).to_vec();
        results.push((*node, shape, data));
    }
    let _ = gpu_dtype; // reserved for a future non-f32 readback path

    // one fault check per gathering dispatch, in program order -- the first
    // recorded fault anywhere wins, matching `crate::metal::check_gather_fault`'s
    // own "return on first faulted slot" posture.
    for (node, buffer, extents) in &fault_staging {
        let bytes = map_read(&plan.device, buffer)?;
        let slots = read_u32_bytes(&bytes)?;
        for (slot, recorded) in slots.into_iter().enumerate() {
            if recorded != 0 {
                return Err(TensorError::GatherIndexOutOfRange {
                    node: *node,
                    index: i64::from(recorded - 1),
                    extent: extents[slot],
                }
                .into());
            }
        }
    }

    let root = plan
        .program
        .len()
        .checked_sub(1)
        .map(|last| NodeId(last as u32))
        .unwrap_or(NodeId(0));
    Ok(Evaluated::from_parts(root, results, None))
}

/// [`execute_plan`] against a name-keyed block set.
///
/// # Errors
/// Propagates name resolution and execution failures.
pub fn execute_plan_named(
    plan: &mut WgpuPlan,
    named: &[(&str, QuantizedBlock<'_>)],
) -> Result<Evaluated, WgpuError> {
    let blocks = resolve_named_blocks(&plan.program, named)?;
    execute_plan(plan, &blocks)
}

#[cfg(test)]
mod layout_parity_tests;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use alloc::vec;

    use proxima_numeric::DType;
    use proxima_tensor::{Extent, IndexMap, ScalarOp, append, bind, infer, map};

    use super::*;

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
        let tanh = append(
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
            &[tanh],
            proxima_numeric::NumericPolicy::default(),
        )
        .expect("bind succeeds");
        bound.into_iter().next().expect("one bound op")
    }

    #[test]
    fn pack_reduce_uniforms_rejects_an_elementwise_bound_op() {
        let bound = elementwise_tanh_op(8);
        let error =
            pack_reduce_uniforms(&bound).expect_err("an elementwise chain is not a Reduce fold");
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
    fn pack_scan_uniforms_rejects_an_elementwise_bound_op() {
        let bound = elementwise_tanh_op(8);
        let error =
            pack_scan_uniforms(&bound).expect_err("an elementwise chain is not a Reduce fold");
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
    fn packed_block_bytes_slice_rejects_a_float32_block() {
        let data = [1.0f32, 2.0, 3.0];
        let block = QuantizedBlock::Float32(&data);
        let error = packed_block_bytes_slice(NodeId(0), &block)
            .expect_err("a float32 block has no packed byte slice");
        assert!(matches!(
            error,
            EmitError::RenderKindMismatch {
                expected: "a packed (non-float32) block",
                found: "float32",
                ..
            }
        ));
    }
}

/// ROW 327: [`plan`] attributes each [`QuantizedBlock`] in `blocks` to the
/// node at the same position in [`block_node_ids`]'s output -- this crate's
/// documented positional contract, mirroring `crate::metal`'s own
/// `block_node_attribution_tests`. A caller whose `blocks` order disagrees
/// with its own program's declaration order used to have that mismatch
/// surface as an unrelated `WgpuError::UnsupportedBlock` (whichever node
/// lost its packed classification) instead of the precise, node-carrying
/// `InputSizeMismatch` these tests pin.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod block_node_attribution_tests {
    use alloc::vec;

    use proxima_numeric::DType;
    use proxima_tensor::{
        Extent, IndexMap, Keep, Reduce, ReduceInit, ScalarOp, TensorError, append, projection,
    };

    use super::{Codec, NodeId, Op, QuantizedBlock, WgpuError, plan};

    /// `activation -> weight -> product -> sum`: the activation node is
    /// declared FIRST (`NodeId(0)`), the quantized weight node SECOND
    /// (`NodeId(1)`) -- the reverse of the order a caller who lists `blocks`
    /// weight-first (a natural "formula" reading order) would need. Returns
    /// the program and both nodes in DECLARATION order.
    fn activation_first_matmul_program(
        tokens: u32,
        out_dim: u32,
        in_dim: u32,
    ) -> (Vec<Op>, NodeId, NodeId) {
        let mut program = Vec::new();
        let activation = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(tokens), Extent::Static(in_dim)],
                name: None,
            },
        );
        let weight = append(
            &mut program,
            Op::Input {
                dtype: DType::UINT8,
                shape: vec![Extent::Static(out_dim), Extent::Static(in_dim)],
                name: None,
            },
        );
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: vec![
                    (weight, IndexMap::Affine(projection(3, &[1, 2]))),
                    (activation, IndexMap::Affine(projection(3, &[0, 2]))),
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
                in_map: IndexMap::Affine(projection(3, &[0, 1, 2])),
                out_map: IndexMap::Affine(projection(3, &[0, 1])),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        (program, activation, weight)
    }

    /// The ROW 327 repro: `blocks` lists the weight FIRST even though the
    /// program declares the activation first. The activation's declared
    /// shape (16x16=256 elements) is engineered to equal one Q6_K
    /// super-block's decode count (256), so the misattributed pair
    /// (activation node, weight's Q6_K block) passes the per-node shape
    /// check silently -- exactly the "silently attributed" half of ROW
    /// 327 -- and the mismatch only becomes visible at the SECOND pair
    /// (weight node, activation's Float32 block: declared 8x16=128 elements
    /// vs. the 256 actually handed).
    #[test]
    fn weight_first_blocks_against_activation_first_program_names_the_true_node() {
        let (program, _activation, weight) = activation_first_matmul_program(16, 8, 16);
        let activation_data = [0.0f32; 256]; // 16 tokens * 16 in_dim
        let packed_weight = [0u8; 210]; // one Q6_K super-block, decodes to 256 elements

        // MISORDERED: weight's block first, activation's block second --
        // `block_node_ids(&program)` is `[activation, weight]`, so this is
        // the opposite order.
        let blocks = [
            QuantizedBlock::Packed {
                codec: Codec::Q6K,
                bytes: &packed_weight,
            },
            QuantizedBlock::Float32(&activation_data),
        ];

        let error = match plan(&program, &[], &blocks, &[]) {
            Ok(_) => panic!("misordered blocks must never silently plan"),
            Err(error) => error,
        };

        match error {
            WgpuError::Tensor(TensorError::InputSizeMismatch {
                node,
                expected,
                found,
            }) => {
                assert_eq!(
                    node, weight,
                    "the weight node -- 8x16=128 declared elements -- must be the node \
                     named, not a downstream node the misattribution happened to also \
                     affect"
                );
                assert_eq!(expected, 128, "weight's own declared element count");
                assert_eq!(
                    found, 256,
                    "the activation's Float32 block landed on the weight node, carrying \
                     the ACTIVATION's element count"
                );
            }
            other => panic!(
                "expected InputSizeMismatch naming node {weight:?} once the shape check \
                 runs before packed classification; got {other:?} instead"
            ),
        }
    }

    /// Same shape as above, correctly ordered blocks (activation first,
    /// matching `block_node_ids`'s `[activation, weight]` declaration
    /// order): must plan cleanly, proving the fix only rejects genuine
    /// mismatches, never a correctly-ordered call.
    #[test]
    fn declaration_ordered_blocks_plan_cleanly() {
        let (program, _activation, _weight) = activation_first_matmul_program(16, 16, 16);
        let activation_data = [0.0f32; 256]; // 16 tokens * 16 in_dim
        let packed_weight = [0u8; 210]; // one Q6_K super-block, decodes to 256 = 16 * 16

        let blocks = [
            QuantizedBlock::Float32(&activation_data),
            QuantizedBlock::Packed {
                codec: Codec::Q6K,
                bytes: &packed_weight,
            },
        ];

        match plan(&program, &[], &blocks, &[]) {
            Ok(_) => {}
            Err(WgpuError::NoAdapter | WgpuError::NoDevice(_)) => {
                // Keep the structural assertion usable on CI and developer
                // hosts without a Vulkan/Metal adapter.  The shape and block
                // attribution checks happen before device acquisition.
            }
            Err(error) => panic!("declaration-ordered blocks must plan: {error:?}"),
        }
    }
}

/// The shared bind-and-lower stage must hand WGSL exactly the ops its own inline sequence
/// (infer, bind under the caller's policy, lower under the caller's policy) produced.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod bind_lowered_tests {
    use alloc::vec;

    use proxima_numeric::{DType, NumericPolicy};
    use proxima_tensor::spec::{elementwise, non_causal_attention_halves, reduce_like};
    use proxima_tensor::{
        Extent, NodeId, Op, QuantizedBlock, ReduceInit, ScalarOp, TensorError, append, infer,
    };

    use super::{Codec, LeafFormats, WgpuError, WgslCaps, executes_for_caps};
    use crate::bind_plan::{BindConfig, bind_lowered, bind_plan};

    const Q4K_BLOCK_BYTES: usize = 144;
    const Q4K_BLOCK_ELEMENTS: usize = 256;

    fn float_input(program: &mut Vec<Op>, extents: &[u32]) -> NodeId {
        append(
            program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: extents
                    .iter()
                    .map(|extent| Extent::Static(*extent))
                    .collect(),
                name: None,
            },
        )
    }

    fn matmul_program(tokens: u32, out_dim: u32, in_dim: u32) -> Vec<Op> {
        let mut program = Vec::new();
        let activation = float_input(&mut program, &[tokens, in_dim]);
        let weight = float_input(&mut program, &[out_dim, in_dim]);
        let product = elementwise(
            &mut program,
            DType::FLOAT32,
            ScalarOp::Multiply,
            &[(weight, "ok->tok"), (activation, "tk->tok")],
        )
        .expect("product appends");
        reduce_like(
            &mut program,
            ScalarOp::Add,
            ReduceInit::Zero,
            product,
            "tok->tok",
            "to->tok",
        )
        .expect("reduce appends");
        program
    }

    fn long_sum_program() -> Vec<Op> {
        let mut program = Vec::new();
        let rows = float_input(&mut program, &[4, 4096]);
        reduce_like(
            &mut program,
            ScalarOp::Add,
            ReduceInit::Zero,
            rows,
            "rk->rk",
            "r->rk",
        )
        .expect("reduce appends");
        program
    }

    fn attention_program() -> Vec<Op> {
        let mut program = Vec::new();
        let q_even = float_input(&mut program, &[2, 1, 4]);
        let q_odd = float_input(&mut program, &[2, 1, 4]);
        let k_even = float_input(&mut program, &[8, 1, 4]);
        let k_odd = float_input(&mut program, &[8, 1, 4]);
        let v = float_input(&mut program, &[8, 1, 4]);
        let scale = append(
            &mut program,
            Op::Constant {
                dtype: DType::FLOAT32,
                shape: Vec::new(),
                value: 0.5,
            },
        );
        non_causal_attention_halves(&mut program, q_even, q_odd, k_even, k_odd, v, scale)
            .expect("attention appends");
        program
    }

    fn input_elements(program: &[Op]) -> Vec<usize> {
        let shapes = infer(program, &[]).expect("fixture infers");
        program
            .iter()
            .enumerate()
            .filter(|(_, op)| matches!(op, Op::Input { .. }))
            .map(|(position, _)| {
                shapes.of(NodeId(position as u32)).iter().product::<u64>() as usize
            })
            .collect()
    }

    fn fixtures() -> Vec<(&'static str, Vec<Op>, Option<usize>)> {
        vec![
            ("dense matmul", matmul_program(16, 16, 16), None),
            ("q4_K matmul", matmul_program(4, 4, 256), Some(1)),
            ("long reduce", long_sum_program(), None),
            ("attention", attention_program(), None),
        ]
    }

    #[test]
    fn the_shared_stage_lowers_wgsl_ops_exactly_as_the_inline_sequence_did() {
        let caps = WgslCaps {
            subgroup_size: Some(32),
            ..WgslCaps::default()
        };
        let facts = executes_for_caps(&caps);
        let policies = [
            NumericPolicy::default(),
            NumericPolicy::bit_exact(),
            NumericPolicy::llama_relaxed(),
        ];
        let fixtures = fixtures();
        assert!(!fixtures.is_empty(), "no fixtures compared nothing");
        let mut compared = 0;
        let mut tree_folds = 0;
        for (name, program, packed_input) in &fixtures {
            let counts = input_elements(program);
            let floats: Vec<Vec<_>> = counts.iter().map(|count| vec![0.0; *count]).collect();
            let packed = vec![
                0u8;
                counts
                    .last()
                    .map_or(0, |count| count / Q4K_BLOCK_ELEMENTS * Q4K_BLOCK_BYTES)
            ];
            let blocks: Vec<QuantizedBlock<'_>> = floats
                .iter()
                .enumerate()
                .map(|(index, data)| match packed_input {
                    Some(position) if *position == index => QuantizedBlock::Packed {
                        codec: Codec::Q4K,
                        bytes: &packed,
                    },
                    _ => QuantizedBlock::Float32(data),
                })
                .collect();
            for policy in policies {
                let shapes = infer(program, &[]).expect("fixture infers");
                let root = NodeId((program.len() - 1) as u32);
                let formats = LeafFormats::from_blocks(program, &blocks);
                let config = BindConfig::new(policy, true, &formats);
                let mut inline = bind_plan(program, &shapes, &[root], &config, &facts)
                    .expect("inline bind succeeds")
                    .resolved;
                crate::lowering::lower(&mut inline, policy, &facts);
                let no_formats = LeafFormats::none();
                let shared_config = BindConfig::new(policy, true, &no_formats);
                let (bound, ..) = bind_lowered::<TensorError>(
                    program,
                    &[],
                    &blocks,
                    &[],
                    &shared_config,
                    &facts,
                    |_| Ok(()),
                )
                .expect("shared stage succeeds");
                assert_eq!(bound.resolved, inline, "{name} under {policy:?}");
                if policy == NumericPolicy::llama_relaxed() {
                    tree_folds += bound
                        .resolved
                        .iter()
                        .filter(|op| op.reduce_folds_as_tree)
                        .count();
                }
                compared += 1;
            }
        }
        assert_eq!(compared, fixtures.len() * policies.len());
        assert!(
            tree_folds > 0,
            "no fixture folded as a tree under llama_relaxed, so the lowered field was never compared"
        );
    }

    #[test]
    fn wgsl_schedule_wave_width_equals_the_adapter_subgroup_size_and_nothing_else_is_known() {
        let caps = WgslCaps {
            subgroup_size: Some(32),
            ..WgslCaps::default()
        };

        let facts = executes_for_caps(&caps);

        assert_eq!(facts.wave_width, caps.subgroup_size);
        assert_eq!(facts.multiprocessors, None);
        assert_eq!(facts.stage_budget_bytes, None);
        assert_eq!(executes_for_caps(&WgslCaps::default()).wave_width, None);
    }

    #[test]
    fn a_failing_shape_check_runs_before_the_bind_and_its_error_is_returned() {
        let program = matmul_program(4, 4, 4);
        let no_formats = LeafFormats::none();
        let config = BindConfig::new(NumericPolicy::default(), true, &no_formats);
        let facts = executes_for_caps(&WgslCaps::default());
        let error = bind_lowered::<WgpuError>(&program, &[], &[], &[], &config, &facts, |_| {
            Err(WgpuError::ResourceOverflow)
        })
        .expect_err("the check refuses");
        assert!(matches!(error, WgpuError::ResourceOverflow));
    }
}
