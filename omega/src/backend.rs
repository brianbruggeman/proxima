//! The backend-agnostic entry point: one `plan_named`/`execute_plan_named`
//! pair that runs a named-block program on whichever [`Engine`] the caller
//! names, without that caller ever writing `proxima_tensor::cpu` or
//! `omega::metal` itself.
//!
//! # Why this is not just "call whichever one is reachable"
//!
//! `proxima_tensor::cpu` is gated on `feature = "std"` alone
//! (`proxima-tensor/src/lib.rs:204`), and BOTH of omega's own `cpu` and
//! `metal` features turn `proxima-tensor/std` on (`cpu` needs it for the
//! evaluator itself; `metal` needs it because the driver's own prepare
//! pipeline uses `Evaluated`/`QuantizedBlock`/`resolve_named_blocks`, all
//! std-gated). So in a `--features std,metal` build with omega's `cpu`
//! feature OFF, `proxima_tensor::cpu` is still importable — reachability of
//! the CPU evaluator says nothing about whether the CPU backend was meant to
//! be compiled in. Every arm below is therefore gated on OMEGA'S OWN feature
//! (`#[cfg(feature = "cpu")]`, `#[cfg(feature = "metal")]`), never on
//! whether `proxima_tensor::cpu` happens to be visible.
//!
//! # Two engines, two drivers for one of them
//!
//! There are two places an op runs: a CPU core, or a GPU. [`Engine`] names
//! exactly that, `{ Cpu, Gpu }`. `Metal`/`Wgpu`/`Vulkan`/`Cuda` were never
//! peers of `Cpu` — `Metal` and `Wgpu` are two DRIVERS reaching the same Gpu
//! engine (same `BoundOp` descriptor, same emit-then-drive split, an MSL vs
//! a WGSL emitter), which [`GpuDriver`] now names; `Vulkan`/`Npu`/`Ane` were
//! name reservations with no lowering and are deleted, not carried; `Cuda`
//! is an optional driver (`cuda-driver`) over `crate::cuda`'s source emitter,
//! and is a variant of [`GpuDriver`] only when that feature is enabled. See
//! `docs/bench-campaigns/2026-09-03-gpu-one-risc/design-2026-09-04/design-final.md`
//! §B.4 for the collapse this replaces (`Backend`'s prior seven variants,
//! three of which executed).
//!
//! [`GpuDriver::for_target`] resolves the driver ONCE per compiled target
//! from cargo features and `target_os`, mirroring the `cfg!` cascade this
//! module always ran per call. [`plan_named`] additionally takes an
//! `Option<GpuDriver>` override so a caller that has BOTH drivers compiled in
//! (a parity harness measuring Metal against wgpu on the same host) can force
//! one rather than accept whichever `for_target` prefers; production callers
//! pass `None` and get the same per-target resolution [`GpuDriver::for_target`]
//! always gave.
//!
//! # Selection is per-call, not process-wide
//!
//! [`plan_named`] takes `engine: Engine` as a plain argument — an explicit
//! choice made by the caller for THIS call, not a cached global one call
//! reads and every later call inherits. [`Engine::from_env`] exists only as
//! a convenience a caller may use to *compute* that argument (the same
//! environment resolution performed by [`proxima_tensor::cpu`]'s
//! `matmul_worker_count` for `PROXIMA_MATMUL_WORKERS`), never as
//! something `plan_named`/`execute_plan_named` consult on their own — so one
//! process can plan one program on [`Engine::Cpu`] and the next on
//! [`Engine::Gpu`] without touching an environment variable in between.
//! `OMEGA_BACKEND` still accepts the legacy `metal`/`wgpu` names for one
//! release, mapped to `Engine::Gpu` with a [`proxima_telemetry::warn!`]
//! deprecation event — see [`Engine::from_env`]'s own doc.
//!
//! # Why plan/execute is not a `Pipe`
//!
//! Adjudicated 2026-08-30 with both call sites written out: wrapping the pair
//! as a pipe passes the pipe question (it is the `AdamStep` shape — interior-
//! mutable state, `call` delegating to the free function) but fails the
//! relocation question. The call sites are line-for-line equivalent, every
//! resilience combinator requires `SendPipe` while an interior-mutable `Plan`
//! is `!Sync`, and nothing downstream consumes `Evaluated` as a pipe input —
//! so a wrapper would relocate the impl without enabling any composition. The
//! free-function pair stays.

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cuda-driver")]
pub mod hip;
mod stage_totals;
#[cfg(feature = "wgpu-backend")]
pub mod wgpu;
pub use stage_totals::{
    StagePhases, StageTotals, record_block_copied, record_pipeline_compile, record_stage_phases,
    stage_totals,
};

use crate::config::{KvPaddingPolicy, RuntimeConfig, SelectionMode};
use conflaguration::Validate;
use core::ops::Range;
use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "cuda-driver")]
use std::sync::OnceLock;
use std::time::Instant;

use proxima_numeric::{NumericFormat, NumericPolicy};
#[cfg(feature = "cpu")]
use proxima_tensor::cpu::CpuStepPlan;
use proxima_tensor::cpu::ExpertSource;
use proxima_tensor::{Evaluated, Executes, NodeId, Op, QuantizedBlock, TensorError};

#[cfg(proxima_lower_front)]
use crate::bind_plan::{Lowered, lower_for};
#[cfg(proxima_lower_front)]
use crate::block_contract::BlockContractError;
#[cfg(proxima_lower_front)]
use crate::lowered_cache::{self, LoweredKey, LoweringPolicy};
#[cfg(feature = "cpu")]
use crate::{
    cpu_step::{cpu_step_binder, cpu_step_plan},
    lowering::Codec,
};
#[cfg(proxima_lower_front)]
use alloc::borrow::Cow;
#[cfg(proxima_lower_front)]
use proxima_tensor::Form;
#[cfg(feature = "cpu")]
use proxima_tensor::bind::LeafFormats;
#[cfg(feature = "cpu")]
use proxima_tensor::config::TensorExecutionConfig;
#[cfg(feature = "cpu")]
use proxima_tensor::cpu::{
    BufferPools, StepOptions, cpu_tensor_reserved_bytes, evaluate_quantized_named_with_config,
};
#[cfg(any(
    feature = "cpu",
    feature = "wgpu-backend",
    feature = "cuda-driver",
    all(feature = "metal", target_os = "macos")
))]
use proxima_tensor::resolve_named_blocks;
#[cfg(feature = "cpu")]
use proxima_tensor::{BoundOp, Shapes};

#[cfg(feature = "cuda-driver")]
use crate::cuda_driver::{CudaDriver, CudaDriverError, PlanPolicy};
#[cfg(feature = "cuda-driver")]
use crate::derived_quantize::validate_storage;
#[cfg(feature = "cuda-driver")]
use crate::gpu_runtime::GpuRuntime;
#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::metal::{self, MetalError};
#[cfg(feature = "wgpu-backend")]
use crate::wgpu_driver::{self, WgpuError};

#[cfg(feature = "cpu")]
type CpuInputContract = (NodeId, Option<Codec>, bool, usize);

/// Where an op runs. Two variants, because there are two places: a CPU core
/// and a GPU. `Metal`/`Wgpu`/`Vulkan`/`Cuda` are DRIVERS of the Gpu engine,
/// not peers of the Cpu engine ([`GpuDriver`]), and `Npu`/`Ane` were name
/// reservations with no lowering — deleted, not carried. A caller can still
/// name `Engine::Gpu` in a build with neither GPU driver feature on and get
/// back an honest [`BackendError::NoGpuDriver`] instead of a type that does
/// not exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Engine {
    Cpu,
    Gpu,
}

impl Engine {
    /// The name [`core::str::FromStr`] parses back into this variant — used
    /// for error messages and for [`Engine::from_env`]'s own parsing, so the
    /// two never drift on what an engine is called.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Engine::Cpu => "cpu",
            Engine::Gpu => "gpu",
        }
    }

    /// Reads `OMEGA_BACKEND` for this resolution. Parsing is cheap and keeping
    /// the read live makes test and embedding-process environment changes
    /// deterministic instead of pinning the first caller's value.
    ///
    /// Accepts `cpu`/`gpu`. For one release it also accepts the legacy
    /// `metal`/`wgpu` names, mapped to [`Engine::Gpu`] with a
    /// [`proxima_telemetry::warn!`] deprecation event — a caller that named a
    /// driver instead of an engine gets the engine, once, loudly, rather than
    /// a silent behavior change.
    ///
    /// This is a DEFAULT a caller may use to compute the `engine` argument
    /// [`plan_named`] takes; it is never read by [`plan_named`] or
    /// [`execute_plan_named`] themselves, so calling this once and then
    /// calling `plan_named` with an explicit [`Engine`] on the very next line
    /// runs that program on whichever engine was passed, not on whatever
    /// this returned.
    ///
    /// Unset or empty falls back to [`Engine::Gpu`] when
    /// [`GpuDriver::for_target`] resolves a driver, otherwise [`Engine::Cpu`].
    /// A name nothing above recognizes is an error, not a silent fallback —
    /// a typo in `OMEGA_BACKEND` must not be free to run on whatever engine
    /// happened to be compiled in instead.
    ///
    /// # Errors
    /// [`BackendError::UnknownName`] when `OMEGA_BACKEND` is set to a name
    /// this does not recognize.
    pub fn from_env() -> Result<Engine, BackendError> {
        Engine::from_vars(|name| std::env::var(name).ok())
    }

    /// [`Engine::from_env`] over an injected variable lookup, so a caller (or
    /// a test) supplies `OMEGA_BACKEND` without touching the process environment.
    ///
    /// # Errors
    /// [`BackendError::UnknownName`] when the lookup yields a name this does
    /// not recognize.
    pub fn from_vars(lookup: impl Fn(&str) -> Option<String>) -> Result<Engine, BackendError> {
        let raw = lookup("OMEGA_BACKEND").unwrap_or_default();
        if raw.is_empty() {
            return Ok(Engine::default_compiled());
        }
        match raw.as_str() {
            "metal" | "wgpu" => {
                warn_deprecated_driver_name(&raw);
                Ok(Engine::Gpu)
            }
            _ => raw
                .parse::<Engine>()
                .inspect_err(|error| warn_unknown_backend_env(&raw, error)),
        }
    }

    fn default_compiled() -> Engine {
        if GpuDriver::for_target().is_some() {
            Engine::Gpu
        } else {
            Engine::Cpu
        }
    }
}

/// Which driver renders the Gpu engine on this target. Resolved ONCE at
/// plan/schedule time from the compiled features and `target_os`, never
/// carried per op — every Gpu op on a host uses the same driver unless a
/// caller of [`plan_named`] explicitly overrides it (a parity harness
/// comparing both drivers on one host).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuDriver {
    Metal,
    Wgpu,
    #[cfg(feature = "cuda-driver")]
    Cuda,
    /// AMD HIP through the CUDA renderer's HIP dialect; `wave` is the configured width, `None` reads it from the device, and `device` is the ordinal the plan opens.
    #[cfg(feature = "cuda-driver")]
    Hip {
        wave: Option<crate::cuda::HipWave>,
        device: u32,
    },
}

impl GpuDriver {
    /// The resolution this module's `cfg!` cascade always performed per
    /// call, hoisted to one place instead of once per `match backend` arm.
    /// Prefers Metal when both drivers are compiled (the driver a
    /// GPU-capable macOS caller actually wants by default).
    #[must_use]
    pub const fn for_target() -> Option<Self> {
        if cfg!(all(feature = "metal", target_os = "macos")) {
            Some(Self::Metal)
        } else if cfg!(feature = "wgpu-backend") {
            Some(Self::Wgpu)
        } else if cfg!(feature = "cuda-driver") {
            #[cfg(feature = "cuda-driver")]
            {
                Some(Self::Cuda)
            }
            #[cfg(not(feature = "cuda-driver"))]
            {
                None
            }
        } else {
            None
        }
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            GpuDriver::Metal => "metal",
            GpuDriver::Wgpu => "wgpu",
            #[cfg(feature = "cuda-driver")]
            GpuDriver::Cuda => "cuda",
            #[cfg(feature = "cuda-driver")]
            GpuDriver::Hip { .. } => "hip",
        }
    }

    /// Bytes this driver's device has allocated right now, `None` when the
    /// driver cannot report. Metal reads its own device count; CUDA reads the
    /// already-initialized shared driver's device use since that driver was created
    /// and never opens a context to answer, so it is `None` before the first plan binds.
    #[must_use]
    pub fn allocated_device_bytes(self) -> Option<u64> {
        match self {
            GpuDriver::Metal => {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                {
                    crate::metal::current_allocated_size()
                }
                #[cfg(not(all(feature = "metal", target_os = "macos")))]
                {
                    None
                }
            }
            GpuDriver::Wgpu => None,
            #[cfg(feature = "cuda-driver")]
            GpuDriver::Cuda => match CUDA_DRIVER.get() {
                Some(Ok(driver)) => driver.allocated_bytes(),
                _ => None,
            },
            #[cfg(feature = "cuda-driver")]
            GpuDriver::Hip { .. } => None,
        }
    }

    /// Pays this driver's one-time setup now so the first real program does not: Metal creates
    /// the device and queue, starts the shader compiler service and wakes the GPU; CUDA opens
    /// its context and stream (the shared driver every plan binds through). Wgpu and HIP have
    /// nothing lazy to pay here. Idempotent, and safe to call from a worker thread while the
    /// caller prepares host data; the cpu engine has no driver and so nothing to call.
    ///
    /// # Errors
    /// The driver's own refusal: no device, or a context that cannot open.
    pub fn warm(self) -> Result<(), BackendError> {
        match self {
            GpuDriver::Metal => {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                {
                    crate::metal::warm()?;
                }
                Ok(())
            }
            GpuDriver::Wgpu => Ok(()),
            #[cfg(feature = "cuda-driver")]
            GpuDriver::Cuda => cuda_driver().map(|_| ()),
            #[cfg(feature = "cuda-driver")]
            GpuDriver::Hip { .. } => Ok(()),
        }
    }

    /// Whether this driver keeps a K cache stored as `key` and a V cache stored as `value` on the
    /// device between steps: it reads both ([`Self::admits_kv_cache`]) and its encode render
    /// accepts them, so the step's rows land in the cache's format.
    ///
    /// # Errors
    /// A message naming the driver and the format it does not admit or encode.
    pub fn admits_kv_carry(self, key: &NumericFormat, value: &NumericFormat) -> Result<(), String> {
        self.admits_kv_cache(key, value)?;
        #[cfg(feature = "cuda")]
        if !matches!(self, GpuDriver::Metal) {
            let dialect = crate::cuda_encode::CudaEncode {
                target: crate::cuda::target::Target::CUDA,
            };
            return [key, value].into_iter().try_for_each(|format| {
                crate::encode_render::encode_kernel_refusal(&dialect, format).map_err(|reason| {
                    format!(
                        "the {} driver cannot encode a {format:?} cache: {reason}",
                        self.name()
                    )
                })
            });
        }
        Ok(())
    }

    /// The driver `config` names for its engine, `None` on `cpu`.
    ///
    /// # Errors
    /// [`BackendError`] when the engine or driver name is unknown, or a named driver
    /// is not compiled into this build.
    pub fn from_config(config: &RuntimeConfig) -> Result<Option<Self>, BackendError> {
        let engine: Engine = config.engine.parse()?;
        configured_driver(config, engine)
    }

    /// Capability only: whether this driver renders EVERY `BoundOpKind::CachedAttention`
    /// it is handed, usable before a plan exists. CUDA grants the form but its matcher can
    /// still decline a specific graph (a sink, a packed operand, an unclassed shape), so it
    /// does not claim "every" here; the padding decision itself is the graph property
    /// [`plan_pads_kv`] plus [`device_facts`]. A driver whose device cannot be opened
    /// renders nothing, so it answers `false`.
    #[must_use]
    pub fn renders_fused_cached_attention(self) -> bool {
        device_facts(self, None)
            .is_ok_and(|facts| facts.forms.contains(proxima_tensor::Form::CachedAttention))
    }

    /// Whether this driver's cached attention reads a K cache stored as `key` and a V cache
    /// stored as `value`. Metal answers with the MSL classifier its emitter runs; CUDA and HIP answer
    /// with the cached-attention render's own acceptance: the graph format or a readable scalar or block layout.
    ///
    /// # Errors
    /// A message naming the driver and the format it does not read.
    pub fn admits_kv_cache(self, key: &NumericFormat, value: &NumericFormat) -> Result<(), String> {
        if matches!(self, GpuDriver::Metal) {
            return crate::msl::cached_attention_kv_codecs_for(key, value)
                .map(|_| ())
                .map_err(|error| error.to_string());
        }
        #[cfg(feature = "cuda")]
        return crate::cuda_cached_attention::cached_attention_kv_admits(key, value).map_err(
            |reason| {
                format!(
                    "the {} driver's cached attention does not read this cache: {reason}",
                    self.name()
                )
            },
        );
        #[cfg(not(feature = "cuda"))]
        [key, value]
            .into_iter()
            .find(|format| !format.is_identity_of(&NumericFormat::default()))
            .map_or(Ok(()), |format| {
                Err(format!(
                    "the {} driver's cached attention does not read a {format:?} cache",
                    self.name()
                ))
            })
    }
}

/// Optional packed projection scheduling hints. They grant no numeric rewrites.
/// Targets retain their own legality checks and may ignore unsupported hints.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProjectionTuning {
    /// Maximum cooperating groups for a packed reduction.
    pub split: Option<core::num::NonZeroU64>,
    /// Consecutive bytes handled by one lane.
    pub lane_bytes: Option<core::num::NonZeroUsize>,
    /// Specialize decode reductions at compilation.
    pub literal_decode: bool,
}

impl ProjectionTuning {
    pub(crate) const MAX_SPLIT: usize = 8;
    pub(crate) const MAX_LANE_BYTES: usize = 32;

    /// Keep untrusted serving hints within the same geometry envelope as
    /// the runtime settings. Unsupported hints leave the target default intact.
    #[must_use]
    pub fn from_hints(split: u64, lane_bytes: usize, literal_decode: bool) -> Self {
        Self {
            split: core::num::NonZeroU64::new(split).filter(|n| n.get() <= Self::MAX_SPLIT as u64),
            lane_bytes: core::num::NonZeroUsize::new(lane_bytes)
                .filter(|n| n.is_power_of_two() && n.get() <= Self::MAX_LANE_BYTES),
            literal_decode,
        }
    }
}

/// What a plan is created with for submission, read once at creation by the backend that has the
/// setting and ignored by one that does not. It rides every plan entry
/// (`plan_named_submitted`, `plan_named_exact_submitted`, `plan_named_with_config_submitted`),
/// so no backend-specific call runs after the plan exists. A new type because the entries share
/// no options value: `plan_named` takes positional arguments and `RuntimeConfig` is a settings
/// file the unconfigured entries never see.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Submission {
    /// Scheduling hints for ordinary, refittable plans. Explicit runtime settings take precedence.
    pub projection_tuning: ProjectionTuning,
    /// Metal compute-encoder dispatch type; `Concurrent` unless the caller names `Serial`.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub dispatch_type: metal::DispatchType,
    /// Default command-buffer split count of a decode-shaped plan; `0` reads as one buffer, and
    /// `PROXIMA_COMMAND_BUFFER_CHUNKS` still overrides it per process.
    pub command_buffer_chunks: u32,
    /// Whether the plan is decode-shaped (one new token); the split count above applies only then.
    pub decode_shaped: bool,
    /// Cached-attention axes the plan lowers under; `None` keeps the default schedule, and a
    /// backend other than Metal refuses a requested variant at creation.
    #[cfg(all(
        feature = "metal",
        target_os = "macos",
        feature = "metal-attn-variants"
    ))]
    pub attention_variant: Option<crate::AttentionVariant>,
}

impl Submission {
    /// The facts a plan under this submission lowers with: `facts` themselves unless a variant
    /// names an attention schedule, which only the Metal driver can honour.
    ///
    /// # Errors
    /// [`BackendError::AttentionVariantRequiresMetal`] when a variant is requested for another
    /// driver; the emit error of an axis the Metal emitter cannot render.
    #[cfg(proxima_lower_front)]
    fn facts_for(&self, driver: Driver, facts: Executes) -> Result<Executes, BackendError> {
        #[cfg(all(
            feature = "metal",
            target_os = "macos",
            feature = "metal-attn-variants"
        ))]
        if let Some(variant) = self.attention_variant {
            if !matches!(driver, Driver::Gpu(GpuDriver::Metal)) {
                return Err(BackendError::AttentionVariantRequiresMetal);
            }
            let (_, row_schedule) = crate::msl::AttentionMmaSelection::from_variant(variant)
                .map_err(|(axis, value)| {
                    crate::EmitError::CachedAttentionVariantAxisNotSupported { axis, value }
                })?;
            return Ok(facts.with_attention_schedule(row_schedule.attention_schedule()));
        }
        let _ = driver;
        Ok(facts)
    }
}

/// The program, symbols, named blocks and outputs an entry plans over.
pub type PlanInputs<'a> = (
    &'a [Op],
    &'a [u64],
    &'a [(&'a str, QuantizedBlock<'a>)],
    &'a [NodeId],
);

/// What an entry hands the lowered program to, as one value: the host executor or a GPU driver.
/// The engine and the driver option a caller names resolve into it once ([`Driver::named`],
/// [`Driver::strict`]), so no entry branches on the engine above the facts and the lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Driver {
    Cpu,
    Gpu(GpuDriver),
}

impl Driver {
    /// The policy this driver's executes bind under: a CPU plan quantizes activations unless the
    /// plan is exact, as the evaluators state it, and a GPU driver binds under `numeric` as given.
    /// The entry lowers and seeds under this one policy, so the first execute's bind key equals
    /// the entry's and takes the lowering.
    #[cfg(proxima_lower_front)]
    pub(crate) fn under(self, numeric: NumericPolicy, exact: bool) -> NumericPolicy {
        match self {
            Self::Cpu => numeric.with_activation_quantization(!exact),
            Self::Gpu(_) => numeric,
        }
    }

    /// [`Self::under`] for a configured plan's numeric policy and exactness.
    #[cfg(proxima_lower_front)]
    pub(crate) fn for_config(self, config: &RuntimeConfig) -> NumericPolicy {
        self.under(config.numeric, config.exact_activations)
    }
}

impl From<GpuDriver> for Driver {
    fn from(driver: GpuDriver) -> Self {
        Driver::Gpu(driver)
    }
}

impl Driver {
    /// `plan_named`'s resolution: a GPU engine with no driver named takes [`GpuDriver::for_target`].
    pub(crate) fn named(
        engine: Engine,
        gpu_driver: Option<GpuDriver>,
    ) -> Result<Self, BackendError> {
        Self::strict(engine, gpu_driver.or_else(GpuDriver::for_target))
    }

    /// A GPU engine with no driver is [`BackendError::NoGpuDriver`]; a CPU engine ignores `driver`.
    pub(crate) fn strict(engine: Engine, driver: Option<GpuDriver>) -> Result<Self, BackendError> {
        match engine {
            Engine::Cpu => Ok(Driver::Cpu),
            Engine::Gpu => driver.map(Driver::Gpu).ok_or(BackendError::NoGpuDriver),
        }
    }
}

/// The cached-attention fusion permission a named plan binds with and the plan's rebind keeps:
/// one value, so the bind and a later refit cannot disagree.
#[cfg(proxima_lower_front)]
const NAMED_FUSES_CACHED_ATTENTION: bool = true;

/// [`device_facts`] for either kind of driver: the host executor states [`Executes::CPU`].
///
/// # Errors
/// [`device_facts`]'s, for a GPU driver.
pub(crate) fn driver_facts(
    driver: Driver,
    config: Option<&RuntimeConfig>,
) -> Result<Executes, BackendError> {
    match driver {
        Driver::Cpu => Ok(Executes::CPU),
        Driver::Gpu(gpu) => device_facts(gpu, config),
    }
}

/// The device facts `driver` binds and lowers under: the one supply every planner and probe
/// reads, so bind runs on the facts the driver's own planner would pass to `lower_for`.
/// Metal reads `config.emit` (`None` reads the ambient knobs), WGSL probes the adapter for its
/// caps, CUDA and HIP read the opened runtime's grant (CUDA's carries the probed
/// multiprocessors, HIP's the resolved wave).
///
/// # Errors
/// The driver's feature is not compiled, or its device could not be opened.
pub fn device_facts(
    driver: GpuDriver,
    config: Option<&RuntimeConfig>,
) -> Result<Executes, BackendError> {
    match driver {
        GpuDriver::Metal => {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            {
                Ok(config.map_or_else(
                    || metal::executes_for(&crate::msl::ambient_knobs()),
                    |value| metal::executes_for(&value.emit),
                ))
            }
            #[cfg(not(all(feature = "metal", target_os = "macos")))]
            {
                let _ = config;
                Err(BackendError::NotCompiled {
                    backend: "metal",
                    feature: "metal",
                })
            }
        }
        GpuDriver::Wgpu => {
            #[cfg(feature = "wgpu-backend")]
            {
                let _ = config;
                let (_, caps) = wgpu_driver::probe_adapter()?;
                Ok(wgpu_driver::executes_for_caps(&caps))
            }
            #[cfg(not(feature = "wgpu-backend"))]
            {
                let _ = config;
                Err(BackendError::NotCompiled {
                    backend: "wgpu",
                    feature: "wgpu-backend",
                })
            }
        }
        #[cfg(feature = "cuda-driver")]
        GpuDriver::Cuda => Ok(cuda_driver()?.runtime().executes()),
        #[cfg(feature = "cuda-driver")]
        GpuDriver::Hip { wave, device } => {
            let opened = config.cloned().unwrap_or_else(|| RuntimeConfig {
                hip_device: device,
                ..RuntimeConfig::default()
            });
            Ok(crate::backend::hip::shared::shared_driver(&opened, wave)?
                .runtime()
                .executes())
        }
    }
}

/// Emits the telemetry event for an unrecognized `OMEGA_BACKEND` value.
fn warn_unknown_backend_env(value: &str, error: &BackendError) {
    proxima_telemetry::warn!(%value, %error, "OMEGA_BACKEND names no known backend");
}

/// Emits the deprecation event for the legacy `metal`/`wgpu` `OMEGA_BACKEND`
/// spelling — see [`Engine::from_env`]'s own doc for the one-release grace
/// period this backs.
fn warn_deprecated_driver_name(value: &str) {
    proxima_telemetry::warn!(
        %value,
        "OMEGA_BACKEND names a GPU driver, not an engine; use `gpu` instead (this alias is removed next release)"
    );
}

impl core::str::FromStr for Engine {
    type Err = BackendError;

    fn from_str(value: &str) -> Result<Engine, BackendError> {
        match value {
            "auto" => Ok(Engine::default_compiled()),
            "cpu" => Ok(Engine::Cpu),
            "gpu" => Ok(Engine::Gpu),
            other => Err(BackendError::UnknownName {
                name: other.to_string(),
            }),
        }
    }
}

/// Everything the backend-agnostic wrapper can fail with: an unrecognized
/// engine name, an engine whose feature is not compiled in or that has no
/// execution arm yet, a Gpu request with no compiled driver at all, or a
/// failure the underlying evaluator itself (CPU, Metal, or wgpu) produced.
#[derive(Debug, thiserror::Error)]
pub enum BackendError {
    /// Boxed: the validation error is 104 bytes and would make every `Result<_, BackendError>` large.
    #[error("invalid runtime configuration: {0}")]
    Configuration(Box<conflaguration::Error>),
    #[error("backend `{backend}` cannot enforce `{field}`: {reason}")]
    UnsupportedConstraint {
        backend: &'static str,
        field: &'static str,
        reason: &'static str,
    },
    #[error("backend `{backend}` needs {requested} bytes for `{field}`, exceeding {limit}")]
    ResourceLimit {
        backend: &'static str,
        field: &'static str,
        requested: u64,
        limit: u64,
    },
    #[error("backend `{backend}` overflowed `{field}` accounting")]
    ResourceOverflow {
        backend: &'static str,
        field: &'static str,
    },
    #[error("input contract changed for {node:?}: {reason}")]
    InputContractChanged { node: NodeId, reason: &'static str },
    #[error("no admissible execution candidate")]
    NoAdmissibleCandidate {
        candidates: Vec<CandidateMeasurement>,
    },
    #[error("unknown engine name `{name}`; known engines: cpu, gpu")]
    UnknownName { name: String },

    /// The named engine's cargo feature is off, so nothing behind it was
    /// compiled — never a fallback to whatever IS compiled.
    #[error("backend `{backend}` needs the `{feature}` cargo feature, which is not compiled in")]
    NotCompiled {
        backend: &'static str,
        feature: &'static str,
    },

    /// [`Engine::Gpu`] was requested (directly, or via [`GpuDriver::for_target`]
    /// falling through [`Engine::from_env`]'s default) but neither the
    /// `metal` nor the `wgpu-backend` feature is compiled in.
    #[error("engine `gpu` has no compiled driver; enable the `metal` or `wgpu-backend` feature")]
    NoGpuDriver,

    /// The selected GPU driver has no per-expert buffer-table binding yet.
    /// Refusing a nonempty table prevents a residency decision from being
    /// silently replaced by the original contiguous expert stack.
    #[error("backend `{backend}` cannot bind {source_count} expert source tables")]
    ExpertSourcesUnsupported {
        backend: &'static str,
        source_count: usize,
    },

    /// The named backend's feature is on (its name is reserved,
    /// `Cargo.toml`), but `backend.rs` has no execution arm for it yet —
    /// distinct from [`BackendError::NotCompiled`] so the message tells a
    /// caller which fix applies: turn on a feature, or wait for the driver.
    #[error("backend `{backend}` is compiled in but has no execution arm implemented yet")]
    NotImplemented { backend: &'static str },

    #[error(transparent)]
    Tensor(#[from] TensorError),

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[error(transparent)]
    Metal(#[from] MetalError),

    #[cfg(all(
        feature = "metal",
        target_os = "macos",
        feature = "metal-attn-variants"
    ))]
    #[error(transparent)]
    Attention(#[from] crate::EmitError),

    #[cfg(all(
        feature = "metal",
        target_os = "macos",
        feature = "metal-attn-variants"
    ))]
    #[error("attention variants require a Metal plan")]
    AttentionVariantRequiresMetal,

    #[cfg(feature = "wgpu-backend")]
    #[error(transparent)]
    Wgpu(#[from] WgpuError),

    #[cfg(feature = "cuda-driver")]
    #[error(transparent)]
    Cuda(#[from] CudaDriverError),

    #[cfg(feature = "cuda-driver")]
    #[error(transparent)]
    Hip(#[from] crate::backend::hip::error::HipDriverError),
}

impl From<conflaguration::Error> for BackendError {
    fn from(error: conflaguration::Error) -> Self {
        Self::Configuration(Box::new(error))
    }
}

/// [`Plan::Metal`]'s own payload type. Boxed only under
/// `metal-plan-stable-buffers`: that feature's `BufferArena`/`PlanUniforms`
/// fields grow `metal::Plan` well past [`CpuPlan`]'s size, tripping
/// `clippy::large_enum_variant` on this enum regardless of which arm is
/// active. Unboxed with the feature off, matching this enum's behavior
/// before the card existed -- the indirection is the exception the arena
/// earns, not a cost every build pays.
#[cfg(all(
    feature = "metal",
    target_os = "macos",
    feature = "metal-plan-stable-buffers"
))]
type MetalPlanHandle = alloc::boxed::Box<metal::Plan>;
#[cfg(all(
    feature = "metal",
    target_os = "macos",
    not(feature = "metal-plan-stable-buffers")
))]
type MetalPlanHandle = metal::Plan;

/// A resolved, reusable program for exactly one engine+driver — never a
/// cross-engine union. A future scheduler that wants to hold a CPU plan and
/// a Metal plan for the same program side by side holds two `Plan`s, one per
/// engine, and chooses between them per call; this type does not grow a
/// variant that mixes them. Placement of individual ops ACROSS engines in one
/// pass is a later card (design §B.4) and is not this type's job.
pub enum Plan {
    // plans are built once per graph, never per op; the largest variant differs by feature set, so each large payload is boxed to keep clippy::large_enum_variant quiet in all of them.
    #[cfg(feature = "cpu")]
    Cpu(Box<CpuPlan>),
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal(MetalPlanHandle),
    #[cfg(feature = "wgpu-backend")]
    Wgpu(Box<wgpu_driver::WgpuPlan>),
    #[cfg(feature = "cuda-driver")]
    Cuda(Box<crate::cuda_driver::CudaPlan>),
    #[cfg(feature = "cuda-driver")]
    Rocm(Box<crate::backend::hip::runtime::HipPlan>),
}

/// Raw cold and synchronized execution observations for one candidate.
#[derive(Debug, Clone)]
pub struct CandidateMeasurement {
    pub engine: Engine,
    pub driver: Option<GpuDriver>,
    pub device_identity: String,
    pub cold_plan_ns: Option<u128>,
    pub warmup_ns: Vec<u128>,
    pub execution_ns: Vec<u128>,
    pub execution_sum_ns: Option<u128>,
    pub selected: bool,
    pub rejection: Option<String>,
    pub host_tensor_reserved_bytes: Option<u64>,
    pub device_buffer_reserved_bytes: Option<u64>,
    pub largest_device_buffer_bytes: Option<u64>,
    pub resolved_op_count: usize,
    pub kernel_identities: Vec<String>,
}

impl CandidateMeasurement {
    fn new(engine: Engine, driver: Option<GpuDriver>) -> Self {
        Self {
            engine,
            driver,
            device_identity: driver.map_or_else(|| "cpu".into(), |value| value.name().into()),
            cold_plan_ns: None,
            warmup_ns: Vec::new(),
            execution_ns: Vec::new(),
            execution_sum_ns: None,
            selected: false,
            rejection: None,
            host_tensor_reserved_bytes: None,
            device_buffer_reserved_bytes: None,
            largest_device_buffer_bytes: None,
            resolved_op_count: 0,
            kernel_identities: Vec::new(),
        }
    }
}

/// Build an existing backend plan using the resolved runtime configuration.
///
/// The returned [`Plan`] owns reusable backend state. Configured mode performs
/// no trial executions; measured mode retains each synchronized sample in the
/// returned report and selects the smallest observed arithmetic mean.
///
/// ```
/// # #[cfg(feature = "cpu")]
/// # {
/// use omega::backend::{plan_named_with_config, execute_plan_named};
/// use omega::config::RuntimeConfig;
/// use proxima_numeric::DType;
/// use proxima_tensor::{Extent, NodeId, Op, QuantizedBlock, ScalarOp};
/// use proxima_tensor::map::{self, IndexMap};
/// let program = vec![
///     Op::Input { dtype: DType::FLOAT32, shape: vec![Extent::Static(2)], name: Some("input".into()) },
///     Op::Elementwise { dtype: DType::FLOAT32, body: ScalarOp::Negate,
///         operands: vec![(NodeId(0), IndexMap::Affine(map::projection(1, &[0])))], name: None },
/// ];
/// let input = [1.0, 2.0];
/// let named = [("input", QuantizedBlock::Float32(&input))];
/// let cpu = RuntimeConfig { engine: "cpu".into(), ..RuntimeConfig::default() };
/// let (mut plan, report) = plan_named_with_config(&cpu, &program, &[], &named, &[NodeId(1)])?;
/// assert!(report[0].execution_ns.is_empty());
/// assert_eq!(execute_plan_named(&mut plan, &named)?.root(), &[-1.0, -2.0]);
/// # }
/// # Ok::<(), omega::backend::BackendError>(())
/// ```
pub fn plan_named_with_config(
    config: &RuntimeConfig,
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'_>)],
    outputs: &[NodeId],
) -> Result<(Plan, Vec<CandidateMeasurement>), BackendError> {
    plan_named_with_config_submitted(
        config,
        (program, symbols, named, outputs),
        Submission::default(),
    )
}

/// [`plan_named_with_config`] with the submission settings the plan is created with.
///
/// # Errors
/// Same as [`plan_named_with_config`].
pub fn plan_named_with_config_submitted(
    config: &RuntimeConfig,
    (program, symbols, named, outputs): PlanInputs<'_>,
    submission: Submission,
) -> Result<(Plan, Vec<CandidateMeasurement>), BackendError> {
    config.validate()?;
    if config.selection.mode == SelectionMode::Configured {
        let engine = config.engine.parse()?;
        let driver = configured_driver(config, engine)?;
        let mut measurement = CandidateMeasurement::new(engine, driver);
        let started = Instant::now();
        let mut plan = plan_configured_candidate(
            config,
            engine,
            driver,
            (program, symbols, named, outputs),
            submission,
        )?;
        measurement.cold_plan_ns = Some(started.elapsed().as_nanos());
        fill_candidate_identity(
            &mut plan,
            config,
            program,
            symbols,
            named,
            outputs,
            &mut measurement,
        )?;
        measurement.selected = true;
        return Ok((plan, vec![measurement]));
    }
    let mut measurements: Vec<CandidateMeasurement> = Vec::new();
    let configured_engine = config.engine.parse()?;
    let preferred_driver = configured_driver(config, configured_engine);
    let ordered = ordered_candidates(config)?;
    match preferred_driver {
        Err(error) => {
            let mut rejected = CandidateMeasurement::new(configured_engine, None);
            rejected.device_identity = config.gpu_driver.clone();
            rejected.rejection = Some(error.to_string());
            measurements.push(rejected);
        }
        Ok(driver) if !ordered.contains(&(configured_engine, driver)) => {
            let mut rejected = CandidateMeasurement::new(configured_engine, driver);
            let started = Instant::now();
            rejected.rejection = plan_configured_candidate(
                config,
                configured_engine,
                driver,
                (program, symbols, named, outputs),
                submission,
            )
            .err()
            .map(|error| error.to_string());
            rejected.cold_plan_ns = Some(started.elapsed().as_nanos());
            measurements.push(rejected);
        }
        Ok(_) => {}
    }
    let mut winner: Option<(Plan, usize)> = None;
    for (engine, driver) in ordered {
        let mut measurement = CandidateMeasurement::new(engine, driver);
        let started = Instant::now();
        let planned = plan_configured_candidate(
            config,
            engine,
            driver,
            (program, symbols, named, outputs),
            submission,
        );
        measurement.cold_plan_ns = Some(started.elapsed().as_nanos());
        match planned {
            Ok(mut plan) => {
                let sampled = fill_candidate_identity(
                    &mut plan,
                    config,
                    program,
                    symbols,
                    named,
                    outputs,
                    &mut measurement,
                )
                .and_then(|()| measure_candidate(&mut plan, named, config, &mut measurement));
                if let Err(error) = sampled {
                    measurement.rejection = Some(error.to_string());
                } else {
                    let improves = winner.as_ref().is_none_or(|(_, index)| {
                        candidate_is_better(&measurement, &measurements[*index])
                    });
                    if improves {
                        winner = Some((plan, measurements.len()));
                    }
                }
            }
            Err(error) => measurement.rejection = Some(error.to_string()),
        }
        measurements.push(measurement);
    }
    let Some((plan, index)) = winner else {
        return Err(BackendError::NoAdmissibleCandidate {
            candidates: measurements,
        });
    };
    measurements[index].selected = true;
    Ok((plan, measurements))
}

fn candidate_is_better(candidate: &CandidateMeasurement, incumbent: &CandidateMeasurement) -> bool {
    candidate.rejection.is_none()
        && candidate.execution_sum_ns.is_some()
        && candidate.execution_ns.len() == incumbent.execution_ns.len()
        && candidate.execution_sum_ns < incumbent.execution_sum_ns
}

#[cfg(any(
    feature = "wgpu-backend",
    feature = "cuda-driver",
    all(test, feature = "cpu")
))]
pub(crate) fn checked_resource_sum(values: impl IntoIterator<Item = u64>) -> Option<u64> {
    values.into_iter().try_fold(0_u64, u64::checked_add)
}

fn prefer_candidate<T: PartialEq>(candidates: &mut Vec<T>, preferred: &T) {
    if let Some(position) = candidates
        .iter()
        .position(|candidate| candidate == preferred)
    {
        let preferred = candidates.remove(position);
        candidates.insert(0, preferred);
    }
}

/// `auto` considers HIP last, after every driver `for_target` prefers, and only
/// when the ROCm runtime resolves on this host (a run-time fact, so this cannot
/// live in the `const fn`).
#[cfg(feature = "cuda-driver")]
fn auto_hip_driver(config: &RuntimeConfig) -> Option<GpuDriver> {
    crate::ffi::hip::HipApi::is_available().then(|| hip_driver(config))
}

/// The one place `RuntimeConfig::hip_wave` becomes a driver value; planning
/// reads the wave from the driver, never from the config a second time.
#[cfg(feature = "cuda-driver")]
fn hip_driver(config: &RuntimeConfig) -> GpuDriver {
    GpuDriver::Hip {
        wave: crate::backend::hip::shared::hip_wave_of(config),
        device: config.hip_device,
    }
}

#[cfg(not(feature = "cuda-driver"))]
fn auto_hip_driver(_config: &RuntimeConfig) -> Option<GpuDriver> {
    None
}

fn configured_driver(
    config: &RuntimeConfig,
    engine: Engine,
) -> Result<Option<GpuDriver>, BackendError> {
    if engine == Engine::Cpu {
        return Ok(None);
    }
    match config.gpu_driver.as_str() {
        "auto" => GpuDriver::for_target()
            .or_else(|| auto_hip_driver(config))
            .map(Some)
            .ok_or(BackendError::NoGpuDriver),
        "metal" => Ok(Some(GpuDriver::Metal)),
        "wgpu" => Ok(Some(GpuDriver::Wgpu)),
        "cuda" => {
            #[cfg(feature = "cuda-driver")]
            {
                Ok(Some(GpuDriver::Cuda))
            }
            #[cfg(not(feature = "cuda-driver"))]
            {
                Err(BackendError::NotCompiled {
                    backend: "cuda",
                    feature: "cuda-driver",
                })
            }
        }
        "hip" | "rocm" => {
            #[cfg(feature = "cuda-driver")]
            {
                Ok(Some(hip_driver(config)))
            }
            #[cfg(not(feature = "cuda-driver"))]
            {
                Err(BackendError::NotCompiled {
                    backend: "hip",
                    feature: "cuda-driver",
                })
            }
        }
        _ => Err(BackendError::NoGpuDriver),
    }
}

fn ordered_candidates(
    config: &RuntimeConfig,
) -> Result<Vec<(Engine, Option<GpuDriver>)>, BackendError> {
    let candidates: Vec<_> = [
        (cfg!(feature = "cpu"), (Engine::Cpu, None)),
        (
            cfg!(all(feature = "metal", target_os = "macos")),
            (Engine::Gpu, Some(GpuDriver::Metal)),
        ),
        (
            cfg!(feature = "wgpu-backend"),
            (Engine::Gpu, Some(GpuDriver::Wgpu)),
        ),
    ]
    .into_iter()
    .filter_map(|(compiled, candidate)| compiled.then_some(candidate))
    .collect();
    #[cfg(feature = "cuda-driver")]
    let candidates = candidates
        .into_iter()
        .chain([(Engine::Gpu, Some(GpuDriver::Cuda))])
        .chain(auto_hip_driver(config).map(|driver| (Engine::Gpu, Some(driver))))
        .collect();
    let mut candidates: Vec<_> = candidates;
    let engine = config.engine.parse()?;
    if let Ok(driver) = configured_driver(config, engine) {
        prefer_candidate(&mut candidates, &(engine, driver));
    }
    Ok(candidates)
}

fn measure_candidate(
    plan: &mut Plan,
    named: &[(&str, QuantizedBlock<'_>)],
    config: &RuntimeConfig,
    measurement: &mut CandidateMeasurement,
) -> Result<(), BackendError> {
    for _ in 0..config.selection.resolved_warmup_runs() {
        let started = Instant::now();
        let result = execute_plan_named(plan, named)?;
        measurement.warmup_ns.push(started.elapsed().as_nanos());
        drop(result);
    }
    let mut sum = 0_u128;
    for _ in 0..config.selection.resolved_measurement_runs() {
        let started = Instant::now();
        let result = execute_plan_named(plan, named)?;
        let elapsed = started.elapsed().as_nanos();
        measurement.execution_ns.push(elapsed);
        sum = sum
            .checked_add(elapsed)
            .ok_or(BackendError::ResourceOverflow {
                backend: "selection",
                field: "execution_sum_ns",
            })?;
        drop(result);
    }
    measurement.execution_sum_ns = Some(sum);
    Ok(())
}

fn plan_configured_candidate(
    config: &RuntimeConfig,
    engine: Engine,
    driver: Option<GpuDriver>,
    (program, symbols, named, outputs): PlanInputs<'_>,
    submission: Submission,
) -> Result<Plan, BackendError> {
    plan_driver_configured(
        config,
        Driver::strict(engine, driver)?,
        program,
        symbols,
        named,
        outputs,
        submission,
    )
}

#[cfg(not(proxima_lower_front))]
fn plan_driver_configured(
    config: &RuntimeConfig,
    driver: Driver,
    _program: &[Op],
    _symbols: &[u64],
    _named: &[(&str, QuantizedBlock<'_>)],
    _outputs: &[NodeId],
    _submission: Submission,
) -> Result<Plan, BackendError> {
    match driver {
        Driver::Cpu => Err(BackendError::NotCompiled {
            backend: "cpu",
            feature: "cpu",
        }),
        Driver::Gpu(_) => driver_facts(driver, Some(config)).and(Err(BackendError::NoGpuDriver)),
    }
}

/// The configured entry: facts and one lowering ([`lower_front`]) under `config`, then the one
/// match that hands the lowered program to the CPU plan or to the GPU driver.
#[cfg(proxima_lower_front)]
fn plan_driver_configured(
    config: &RuntimeConfig,
    driver: Driver,
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'_>)],
    outputs: &[NodeId],
    submission: Submission,
) -> Result<Plan, BackendError> {
    let staged = resolve_named_blocks(program, named).map(|blocks| {
        let front = lower_front(
            driver,
            Some(config),
            program,
            symbols,
            &blocks,
            outputs,
            (driver.for_config(config), true),
            (None, &[]),
            submission,
        );
        (blocks, front)
    });
    match driver {
        Driver::Cpu => {
            let (_, front) = staged?;
            plan_cpu_configured(config, (program, symbols, named, outputs), front?)
        }
        Driver::Gpu(gpu) => {
            let (blocks, front) = staged?;
            plan_gpu_configured(config, gpu, (program, symbols), &blocks, front?, submission)
        }
    }
}

/// The CPU's plan admission, run after the lowering: device-buffer constraints refused, the input
/// contract captured, the host tensor envelope checked. `front` is the lowered program when every
/// named block was present at plan time; a plan without one binds on its first execute.
#[cfg(feature = "cpu")]
fn plan_cpu_configured(
    config: &RuntimeConfig,
    (program, symbols, named, outputs): PlanInputs<'_>,
    front: Front<'_>,
) -> Result<Plan, BackendError> {
    for (field, value) in [
        (
            "max_device_buffer_bytes",
            config.constraints.max_device_buffer_bytes,
        ),
        (
            "max_single_device_buffer_bytes",
            config.constraints.max_single_device_buffer_bytes,
        ),
    ] {
        if value.is_some() {
            return Err(BackendError::UnsupportedConstraint {
                backend: "cpu",
                field,
                reason: "cpu plans own no device buffers",
            });
        }
    }
    let (facts, lowered) = front;
    let narrowed = lowered?;
    let input_contract = capture_input_contract(program, named, &narrowed.1.1)?;
    let execution = TensorExecutionConfig::builder()
        .numeric(config.numeric)
        .allow_fusion(config.allow_fusion)
        .exact_activations(config.exact_activations)
        .maybe_max_host_tensor_bytes(config.constraints.max_host_tensor_bytes)
        .build();
    if let Some(limit) = execution.max_host_tensor_bytes {
        let requested = cpu_tensor_reserved_bytes(
            program,
            symbols,
            named,
            outputs,
            &[],
            &execution,
            cpu_step_binder,
        )?;
        if requested > limit {
            return Err(BackendError::ResourceLimit {
                backend: "cpu",
                field: "max_host_tensor_bytes",
                requested,
                limit,
            });
        }
    }
    Ok(Plan::Cpu(Box::new(
        CpuPlan {
            program: program.to_vec(),
            symbols: symbols.to_vec(),
            outputs: outputs.to_vec(),
            free_buffers: BufferPools::default(),
            validated_weight_nodes: None,
            step: cpu_step_plan(
                NumericPolicy::bit_exact().with_activation_quantization(!config.exact_activations),
            ),
            execution_config: Some(execution),
            input_contract,
            bind_memo: None,
        }
        .seeded(Some((facts, Ok(narrowed))), config.numeric),
    )))
}

#[cfg(all(
    not(feature = "cpu"),
    any(
        feature = "wgpu-backend",
        feature = "cuda-driver",
        all(feature = "metal", target_os = "macos")
    )
))]
fn plan_cpu_configured(
    _config: &RuntimeConfig,
    _inputs: PlanInputs<'_>,
    _front: Front<'_>,
) -> Result<Plan, BackendError> {
    Err(BackendError::NotCompiled {
        backend: "cpu",
        feature: "cpu",
    })
}

#[cfg(all(
    feature = "cpu",
    not(any(
        feature = "wgpu-backend",
        feature = "cuda-driver",
        all(feature = "metal", target_os = "macos")
    ))
))]
fn plan_gpu_configured(
    _config: &RuntimeConfig,
    _driver: GpuDriver,
    _inputs: (&[Op], &[u64]),
    _blocks: &[QuantizedBlock<'_>],
    _front: Front<'_>,
    _submission: Submission,
) -> Result<Plan, BackendError> {
    Err(BackendError::NoGpuDriver)
}

/// The GPU half of [`plan_driver_configured`]: `driver` renders and runs the lowered program.
#[cfg(any(
    feature = "wgpu-backend",
    feature = "cuda-driver",
    all(feature = "metal", target_os = "macos")
))]
fn plan_gpu_configured(
    config: &RuntimeConfig,
    driver: GpuDriver,
    (program, symbols): (&[Op], &[u64]),
    blocks: &[QuantizedBlock<'_>],
    front: Front<'_>,
    submission: Submission,
) -> Result<Plan, BackendError> {
    let _ = (program, symbols, submission);
    match driver {
        GpuDriver::Metal => {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            {
                let placement = metal::PlacedPlanOptions {
                    placed_input_nodes: &[],
                    has_output_placements: false,
                    fuse_cached_attention: true,
                    submission,
                };
                Ok(Plan::Metal(
                    metal::plan_configured_lowered(
                        program, symbols, blocks, config, placement, front,
                    )
                    .map_err(map_metal_configuration_error)?
                    .into(),
                ))
            }
            #[cfg(not(all(feature = "metal", target_os = "macos")))]
            {
                let _ = front;
                Err(BackendError::NotCompiled {
                    backend: "metal",
                    feature: "metal",
                })
            }
        }
        GpuDriver::Wgpu => {
            #[cfg(feature = "wgpu-backend")]
            {
                Ok(Plan::Wgpu(Box::new(
                    plan_wgpu_lowered(blocks, Some(config), front)
                        .map_err(map_wgpu_configuration_error)?,
                )))
            }
            #[cfg(not(feature = "wgpu-backend"))]
            {
                let _ = front;
                Err(BackendError::NotCompiled {
                    backend: "wgpu",
                    feature: "wgpu-backend",
                })
            }
        }
        #[cfg(feature = "cuda-driver")]
        GpuDriver::Cuda => {
            let driver = cuda_driver()?;
            let policy = PlanPolicy::configured(config, &front.0);
            Ok(Plan::Cuda(Box::new(
                plan_cuda_lowered(driver, program, symbols, blocks, policy, front)
                    .map_err(map_cuda_configuration_error)?,
            )))
        }
        #[cfg(feature = "cuda-driver")]
        GpuDriver::Hip { wave, .. } => {
            let driver = crate::backend::hip::shared::shared_driver(config, wave)?;
            let policy = PlanPolicy::configured(config, &front.0);
            Ok(Plan::Rocm(Box::new(
                plan_cuda_lowered(&driver, program, symbols, blocks, policy, front)
                    .map_err(map_cuda_configuration_error)?,
            )))
        }
    }
}

#[cfg(feature = "cuda-driver")]
fn map_cuda_configuration_error(error: CudaDriverError) -> BackendError {
    match error {
        CudaDriverError::UnsupportedConstraint { field, reason } => {
            BackendError::UnsupportedConstraint {
                backend: "cuda",
                field,
                reason,
            }
        }
        CudaDriverError::ResourceLimit {
            field,
            requested,
            limit,
        } => BackendError::ResourceLimit {
            backend: "cuda",
            field,
            requested,
            limit,
        },
        CudaDriverError::ResourceOverflow => BackendError::ResourceOverflow {
            backend: "cuda",
            field: "tensor_payload_bytes",
        },
        CudaDriverError::InputContractChanged { node, reason } => {
            BackendError::InputContractChanged { node, reason }
        }
        other => BackendError::Cuda(other),
    }
}

#[cfg(feature = "wgpu-backend")]
fn map_wgpu_configuration_error(error: WgpuError) -> BackendError {
    match error {
        WgpuError::ResourceLimit {
            field,
            requested,
            limit,
        } => BackendError::ResourceLimit {
            backend: "wgpu",
            field,
            requested,
            limit,
        },
        WgpuError::ResourceOverflow => BackendError::ResourceOverflow {
            backend: "wgpu",
            field: "tensor_payload_bytes",
        },
        WgpuError::InputContractChanged { node, reason } => {
            BackendError::InputContractChanged { node, reason }
        }
        other => BackendError::Wgpu(other),
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn map_metal_configuration_error(error: MetalError) -> BackendError {
    match error {
        MetalError::UnsupportedConstraint { field, reason } => {
            BackendError::UnsupportedConstraint {
                backend: "metal",
                field,
                reason,
            }
        }
        MetalError::ResourceLimit {
            field,
            requested,
            limit,
        } => BackendError::ResourceLimit {
            backend: "metal",
            field,
            requested,
            limit,
        },
        MetalError::ResourceOverflow { field } => BackendError::ResourceOverflow {
            backend: "metal",
            field,
        },
        MetalError::InputContractChanged { node, reason } => {
            BackendError::InputContractChanged { node, reason }
        }
        other => BackendError::Metal(other),
    }
}

fn fill_candidate_identity(
    plan: &mut Plan,
    config: &RuntimeConfig,
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'_>)],
    outputs: &[NodeId],
    measurement: &mut CandidateMeasurement,
) -> Result<(), BackendError> {
    #[cfg(any(
        feature = "cpu",
        all(feature = "metal", target_os = "macos"),
        feature = "wgpu-backend",
        feature = "cuda-driver"
    ))]
    match plan {
        #[cfg(feature = "cpu")]
        Plan::Cpu(cpu) => {
            if let Some(resolved) = cpu.lowered_ops(named)? {
                measurement.resolved_op_count = resolved.len();
                measurement.kernel_identities = resolved
                    .iter()
                    .map(|bound| format!("{}:{:?}", bound.node.0, bound.kind))
                    .collect();
            }
            if let Some(execution) = &cpu.execution_config
                && execution.max_host_tensor_bytes.is_some()
            {
                measurement.host_tensor_reserved_bytes = Some(cpu_tensor_reserved_bytes(
                    program,
                    symbols,
                    named,
                    outputs,
                    &cpu.free_buffers.0,
                    execution,
                    cpu_step_binder,
                )?);
            }
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Plan::Metal(metal) => {
            measurement.device_identity = metal.device_identity()?;
            measurement.resolved_op_count = metal.resolved_op_count();
            measurement.kernel_identities = metal.kernel_keys()?;
            if let Some((host, total, largest)) = metal.scoped_reservation() {
                measurement.host_tensor_reserved_bytes = Some(host);
                measurement.device_buffer_reserved_bytes = Some(total);
                measurement.largest_device_buffer_bytes = Some(largest);
            }
        }
        #[cfg(feature = "wgpu-backend")]
        Plan::Wgpu(wgpu) => {
            measurement.device_identity = wgpu.device_identity().to_owned();
            measurement.resolved_op_count = wgpu.resolved_op_count();
            measurement.kernel_identities = wgpu.kernel_identities()?;
            let (host, total, largest) = wgpu.scoped_reservation()?;
            measurement.host_tensor_reserved_bytes = Some(host);
            measurement.device_buffer_reserved_bytes = Some(total);
            measurement.largest_device_buffer_bytes = Some(largest);
        }
        #[cfg(feature = "cuda-driver")]
        Plan::Cuda(cuda) => {
            measurement.device_identity = cuda.device_identity()?;
            measurement.resolved_op_count = cuda.resolved_op_count();
            measurement.kernel_identities = cuda.kernel_identities();
            if config.constraints.max_host_tensor_bytes.is_some()
                || config.constraints.max_device_buffer_bytes.is_some()
                || config.constraints.max_single_device_buffer_bytes.is_some()
            {
                let (host, total, largest) = cuda.scoped_reservation()?;
                measurement.host_tensor_reserved_bytes = Some(host);
                measurement.device_buffer_reserved_bytes = Some(total);
                measurement.largest_device_buffer_bytes = Some(largest);
            }
        }
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(rocm) => {
            measurement.device_identity = rocm.device_identity()?;
            measurement.resolved_op_count = rocm.resolved_op_count();
            measurement.kernel_identities = rocm.kernel_identities();
        }
    }
    let _ = (plan, config, program, symbols, named, outputs, measurement);
    Ok(())
}

#[cfg(feature = "cpu")]
fn capture_input_contract(
    program: &[Op],
    named: &[(&str, QuantizedBlock<'_>)],
    shapes: &Shapes,
) -> Result<Vec<CpuInputContract>, BackendError> {
    let blocks = resolve_named_blocks(program, named)?;
    proxima_tensor::block_node_ids(program)
        .iter()
        .zip(blocks)
        .map(|(node, block)| {
            let expected = shapes
                .of(*node)
                .iter()
                .try_fold(1_usize, |count, extent| {
                    count.checked_mul(usize::try_from(*extent).ok()?)
                })
                .ok_or(BackendError::ResourceOverflow {
                    backend: "cpu",
                    field: "input_elements",
                })?;
            if block.element_count()? != expected {
                return Err(BackendError::InputContractChanged {
                    node: *node,
                    reason: "input element count does not match the planned shape",
                });
            }
            let (codec, integer) = block_codec_identity(block);
            Ok((*node, codec, integer, expected))
        })
        .collect()
}

#[cfg(feature = "cpu")]
fn block_codec_identity(block: QuantizedBlock<'_>) -> (Option<Codec>, bool) {
    match block {
        QuantizedBlock::Float32(_) => (None, false),
        QuantizedBlock::Int32(_) => (None, true),
        QuantizedBlock::Packed { codec, .. } | QuantizedBlock::PackedStrided { codec, .. } => {
            (Some(codec), false)
        }
    }
}

#[cfg(feature = "cpu")]
fn validate_input_contract(
    program: &[Op],
    named: &[(&str, QuantizedBlock<'_>)],
    contract: &[CpuInputContract],
) -> Result<(), BackendError> {
    let blocks = resolve_named_blocks(program, named)?;
    for ((node, codec, integer, elements), block) in contract.iter().zip(blocks) {
        if block_codec_identity(block) != (*codec, *integer) {
            return Err(BackendError::InputContractChanged {
                node: *node,
                reason: "input codec differs from the planned codec",
            });
        }
        if block.element_count()? != *elements {
            return Err(BackendError::InputContractChanged {
                node: *node,
                reason: "input element count differs from the planned shape",
            });
        }
    }
    Ok(())
}

/// The CPU arm's plan state. It wraps the proxima-tensor evaluator rather than lowering through
/// [`Dialect`](crate::render::Dialect): execution calls `proxima_tensor::cpu`, and no text is rendered.
///
/// `proxima_tensor::cpu` has no persistent
/// plan/execute split of its own — `evaluate_quantized_with_scratch`
/// re-runs `infer`/`bind` every call — so "planning" here is exactly the
/// caller-owned pieces that DO persist across calls: the program itself
/// (owned, so the [`Plan`] outlives the caller's borrowed slices) and the
/// reusable scratch
/// `evaluate_quantized_named_with_scratch_and_experts` takes, so
/// repeated [`execute_plan_named`] calls keep reusing the same buffers
/// instead of reintroducing the per-call allocation that function's own
/// `scratch` parameters exist to avoid.
#[cfg(feature = "cpu")]
pub struct CpuPlan {
    program: Vec<Op>,
    symbols: Vec<u64>,
    outputs: Vec<NodeId>,
    /// Freed f32 node buffers and retired f64 norm-island ones, each reused
    /// by the next call.
    free_buffers: BufferPools,
    validated_weight_nodes: Option<std::collections::BTreeSet<NodeId>>,
    /// The bound step this plan retains between calls: bound on the first call and then
    /// only patched when [`refit_cpu_symbols`] moves the symbols.
    step: CpuStepPlan,
    execution_config: Option<TensorExecutionConfig>,
    input_contract: Vec<CpuInputContract>,
    /// The last bind-and-lower the configured path ran: the symbols, effective outputs, step
    /// options and leaf formats the binder was handed, and the ops and shapes it returned. The
    /// program is this plan's own and the facts are always `Executes::CPU`, so those four are the
    /// whole key.
    // the key is the binder's own four arguments plus its two results; a named type would only carry them
    #[allow(clippy::type_complexity)]
    bind_memo: Option<(
        Vec<u64>,
        Vec<NodeId>,
        StepOptions,
        LeafFormats,
        Vec<BoundOp>,
        Shapes,
    )>,
}

/// Resolves a program into a reusable [`Plan`] for `engine`, binding blocks
/// by NAME through [`resolve_named_blocks`] — the same function the CPU
/// evaluator and the Metal driver both already call, so this wrapper cannot
/// introduce a second, drifting name-to-position mapping.
///
/// `gpu_driver` is read only when `engine == Engine::Gpu`: `None` resolves
/// through [`GpuDriver::for_target`] (the production default — one driver per
/// compiled target); `Some(driver)` forces that driver regardless of which
/// `for_target` would have preferred, for a caller with both GPU features
/// compiled that wants to measure them against each other on one host. A
/// `Cpu` engine ignores `gpu_driver` entirely.
///
/// # Errors
/// [`BackendError::NotCompiled`] if the resolved engine/driver's feature is
/// off, [`BackendError::NoGpuDriver`] if `Engine::Gpu` resolves to no driver
/// at all, otherwise whatever the chosen evaluator itself rejects (unresolved
/// names, shape mismatches, unsupported dtypes).
pub fn plan_named(
    engine: Engine,
    gpu_driver: Option<GpuDriver>,
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'_>)],
    outputs: &[NodeId],
    numeric_policy: NumericPolicy,
) -> Result<Plan, BackendError> {
    plan_named_submitted(
        engine,
        gpu_driver,
        (program, symbols, named, outputs),
        numeric_policy,
        Submission::default(),
    )
}

/// [`plan_named`] with the [`Submission`] the plan is created with.
///
/// # Errors
/// Same as [`plan_named`].
pub fn plan_named_submitted(
    engine: Engine,
    gpu_driver: Option<GpuDriver>,
    (program, symbols, named, outputs): PlanInputs<'_>,
    numeric_policy: NumericPolicy,
    submission: Submission,
) -> Result<Plan, BackendError> {
    plan_driver_named(
        Driver::named(engine, gpu_driver)?,
        (program, symbols, named, outputs),
        numeric_policy,
        false,
        submission,
    )
}

/// The front every entry runs before it picks a driver, the CPU's included: the facts the driver binds under,
/// then the one bind-and-lower ([`lower_for`]) over the inputs those facts and `config` state.
/// The result keeps the block-contract error unconverted, so each driver's arm converts it into
/// its own error type after the match, exactly as its planner did when it ran `lower_for` itself.
/// `fuse_cached_attention` and the dense MMA layout reach the bind only for a driver whose facts
/// state [`Form::CallerKnobsAtBind`]; `placed` is checked against the blocks for a configured plan
/// and for a driver whose facts state [`Form::BlocksPairedAtBind`].
///
/// # Errors
/// [`BackendError`] from [`device_facts`].
#[cfg(proxima_lower_front)]
#[allow(clippy::too_many_arguments)] // one context per argument, as `lower_for`; a bundle would only relocate them
pub(crate) fn lower_front<'program>(
    driver: impl Into<Driver>,
    config: Option<&RuntimeConfig>,
    program: &'program [Op],
    symbols: &[u64],
    blocks: &[QuantizedBlock<'_>],
    outputs: &[NodeId],
    knobs: (NumericPolicy, bool),
    storage_and_placed: (Option<NumericFormat>, &[NodeId]),
    submission: Submission,
) -> Result<Front<'program>, BackendError> {
    let driver = driver.into();
    let mut facts = submission.facts_for(driver, driver_facts(driver, config)?)?;
    // Resolve scheduling before lowering. Only tune axes the driver exposes.
    if config.is_none() {
        let tuning = submission.projection_tuning;
        if let (Some(limit), Some(split)) = (&mut facts.packed_k_split_max, tuning.split) {
            *limit = split.get();
        }
        if let (Some(run), Some(bytes)) = (&mut facts.packed_lane_run_bytes, tuning.lane_bytes)
            && let Ok(width) = u32::try_from(bytes.get())
        {
            *run = width;
        }
    }
    let lowered = lower_under(
        &facts,
        config,
        program,
        symbols,
        blocks,
        outputs,
        knobs,
        storage_and_placed,
    );
    Ok((facts, lowered))
}

/// [`lower_front`] under facts the caller already holds: a driver opened over an arbitrary
/// runtime states its own grant, which [`device_facts`] cannot reopen.
#[cfg(proxima_lower_front)]
#[allow(clippy::too_many_arguments)] // one context per argument, as `lower_for`; a bundle would only relocate them
pub(crate) fn lower_under<'program>(
    facts: &Executes,
    config: Option<&RuntimeConfig>,
    program: &'program [Op],
    symbols: &[u64],
    blocks: &[QuantizedBlock<'_>],
    outputs: &[NodeId],
    knobs: (NumericPolicy, bool),
    storage_and_placed: (Option<NumericFormat>, &[NodeId]),
) -> Result<(Cow<'program, [Op]>, Lowered), BlockContractError> {
    let (numeric, fuse_cached_attention) = knobs;
    let (activation_storage, placed) = storage_and_placed;
    let caller_knobs = facts.forms.contains(Form::CallerKnobsAtBind);
    let layout = config
        .map(|value| value.dense_mma_input_layout)
        .filter(|_| !caller_knobs);
    let fusion = (
        config.is_none_or(|value| value.allow_fusion),
        caller_knobs.then_some(fuse_cached_attention),
    );
    let checked =
        (config.is_some() || facts.forms.contains(Form::BlocksPairedAtBind)).then_some(placed);
    let key = LoweredKey {
        program,
        symbols,
        blocks,
        outputs,
        placed: checked,
        policy: LoweringPolicy {
            numeric,
            layout,
            fusion,
            activation_storage,
            facts: *facts,
        },
    };
    lowered_cache::through(key, || {
        lower_for(
            program,
            symbols,
            blocks,
            outputs,
            (numeric, layout),
            fusion,
            activation_storage,
            checked,
            facts,
        )
    })
}

/// What [`lower_front`] returns: the facts the program was lowered under, and the narrowed
/// program with its lowered form or the block-contract refusal.
#[cfg(proxima_lower_front)]
pub(crate) type Front<'program> = (
    Executes,
    Result<(Cow<'program, [Op]>, Lowered), BlockContractError>,
);

/// The named entry ([`plan_named`], [`plan_named_exact`]): facts and one lowering
/// ([`lower_front`]), then the one match that hands the lowered program to the CPU plan or to the
/// GPU driver. `exact_activations` is plan policy the CPU arm reads; a GPU driver is always exact.
#[cfg(proxima_lower_front)]
fn plan_driver_named(
    driver: Driver,
    (program, symbols, named, outputs): PlanInputs<'_>,
    numeric: NumericPolicy,
    exact: bool,
    submission: Submission,
) -> Result<Plan, BackendError> {
    let staged = resolve_named_blocks(program, named).map(|blocks| {
        let front = lower_front(
            driver,
            None,
            program,
            symbols,
            &blocks,
            outputs,
            (driver.under(numeric, exact), NAMED_FUSES_CACHED_ATTENTION),
            (None, &[]),
            submission,
        );
        (blocks, front)
    });
    match driver {
        Driver::Cpu => plan_cpu_named(
            (program, symbols, named, outputs),
            (numeric, exact),
            staged.ok().and_then(|(_, front)| front.ok()),
        ),
        Driver::Gpu(gpu) => {
            let (blocks, front) = staged?;
            plan_gpu_named(
                gpu,
                (program, symbols),
                numeric,
                &blocks,
                front?,
                submission,
            )
        }
    }
}

#[cfg(not(proxima_lower_front))]
fn plan_driver_named(
    driver: Driver,
    _inputs: PlanInputs<'_>,
    _numeric_policy: NumericPolicy,
    _exact_activations: bool,
    _submission: Submission,
) -> Result<Plan, BackendError> {
    match driver {
        Driver::Cpu => Err(BackendError::NotCompiled {
            backend: "cpu",
            feature: "cpu",
        }),
        Driver::Gpu(_) => driver_facts(driver, None).and(Err(BackendError::NoGpuDriver)),
    }
}

/// The CPU half of [`plan_driver_named`]; a `front` of `None` binds on the first execute.
#[cfg(feature = "cpu")]
fn plan_cpu_named(
    (program, symbols, named, outputs): PlanInputs<'_>,
    (numeric_policy, exact_activations): (NumericPolicy, bool),
    front: Option<Front<'_>>,
) -> Result<Plan, BackendError> {
    let plan = if exact_activations {
        plan_named_cpu_exact(
            program,
            symbols,
            named,
            outputs,
            numeric_policy.flash_narrowing,
        )?
    } else {
        plan_named_cpu(program, symbols, named, outputs, numeric_policy)?
    };
    let bound = Driver::Cpu.under(numeric_policy, exact_activations);
    Ok(Plan::Cpu(Box::new(plan.seeded(front, bound))))
}

#[cfg(all(
    not(feature = "cpu"),
    any(
        feature = "wgpu-backend",
        feature = "cuda-driver",
        all(feature = "metal", target_os = "macos")
    )
))]
fn plan_cpu_named(
    _inputs: PlanInputs<'_>,
    _policy: (NumericPolicy, bool),
    _front: Option<Front<'_>>,
) -> Result<Plan, BackendError> {
    Err(BackendError::NotCompiled {
        backend: "cpu",
        feature: "cpu",
    })
}

#[cfg(all(
    feature = "cpu",
    not(any(
        feature = "wgpu-backend",
        feature = "cuda-driver",
        all(feature = "metal", target_os = "macos")
    ))
))]
fn plan_gpu_named(
    _driver: GpuDriver,
    _inputs: (&[Op], &[u64]),
    _numeric_policy: NumericPolicy,
    _blocks: &[QuantizedBlock<'_>],
    _front: Front<'_>,
    _submission: Submission,
) -> Result<Plan, BackendError> {
    Err(BackendError::NoGpuDriver)
}

/// The GPU half of [`plan_driver_named`]: `driver` renders and runs the lowered program.
#[cfg(any(
    feature = "wgpu-backend",
    feature = "cuda-driver",
    all(feature = "metal", target_os = "macos")
))]
fn plan_gpu_named(
    driver: GpuDriver,
    (program, symbols): (&[Op], &[u64]),
    numeric_policy: NumericPolicy,
    blocks: &[QuantizedBlock<'_>],
    front: Front<'_>,
    submission: Submission,
) -> Result<Plan, BackendError> {
    let _ = (program, symbols, numeric_policy, submission);
    match driver {
        GpuDriver::Metal => {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            {
                let plan = metal::plan_lowered_for_entry(
                    program,
                    symbols,
                    blocks,
                    (numeric_policy, None),
                    (&[], (NAMED_FUSES_CACHED_ATTENTION, false)),
                    front,
                    submission,
                )?;
                Ok(Plan::Metal(plan.into()))
            }
            #[cfg(not(all(feature = "metal", target_os = "macos")))]
            {
                let _ = front;
                Err(BackendError::NotCompiled {
                    backend: "metal",
                    feature: "metal",
                })
            }
        }
        GpuDriver::Wgpu => {
            #[cfg(feature = "wgpu-backend")]
            {
                let plan = plan_wgpu_lowered(blocks, None, front)?;
                Ok(Plan::Wgpu(Box::new(plan)))
            }
            #[cfg(not(feature = "wgpu-backend"))]
            {
                let _ = front;
                Err(BackendError::NotCompiled {
                    backend: "wgpu",
                    feature: "wgpu-backend",
                })
            }
        }
        #[cfg(feature = "cuda-driver")]
        GpuDriver::Cuda => {
            let started = Instant::now();
            let driver = cuda_driver()?;
            let driver_us = started.elapsed().as_micros() as u64;
            let planned = Instant::now();
            let policy = PlanPolicy::named(numeric_policy);
            let plan = plan_cuda_lowered(driver, program, symbols, blocks, policy, front)?;
            proxima_telemetry::debug!(
                driver_us = driver_us,
                plan_us = planned.elapsed().as_micros() as u64,
                "cuda plan acquired the shared driver"
            );
            Ok(Plan::Cuda(Box::new(plan)))
        }
        #[cfg(feature = "cuda-driver")]
        GpuDriver::Hip { wave, device } => {
            let config = RuntimeConfig {
                numeric: numeric_policy,
                hip_device: device,
                ..RuntimeConfig::default()
            };
            let driver = crate::backend::hip::shared::shared_driver(&config, wave)?;
            let policy = PlanPolicy::named(numeric_policy);
            let plan = plan_cuda_lowered(&driver, program, symbols, blocks, policy, front)?;
            Ok(Plan::Rocm(Box::new(plan)))
        }
    }
}

/// Runs an already-resolved [`Plan`] against fresh named block data — the
/// serving-loop entry point, called once per token with the CPU's scratch
/// (or the Metal driver's device buffers) reused from the previous call
/// rather than rebuilt.
///
/// # Errors
/// Whatever the chosen backend's own evaluator rejects (unresolved names,
/// shape mismatches, device/driver failures).
// leading underscore on `named`: with every backend feature off, `Plan` has
// no variants and the match below reduces to its never-pattern arm alone,
// which never reads it -- same shape `mark_resident`'s `_resident_names`
// documents below.
pub fn execute_plan_named(
    plan: &mut Plan,
    _named: &[(&str, QuantizedBlock<'_>)],
) -> Result<Evaluated, BackendError> {
    execute_plan_named_with_resident_names(plan, _named, None, None)
}

/// Executes a named plan with a per-step expert substitution table. CPU
/// consumes the table through `proxima-tensor`'s expert-aware evaluator;
/// Metal lowers the descriptor table directly and selects the packed decoder
/// for each routed expert, including mixed-codec HOBBIT substitutions.
///
/// # Errors
/// In addition to [`execute_plan_named`]'s errors, Metal rejects malformed
/// tables (empty, unpacked, unsupported-codec, or wrong-node) with a typed
/// error.
pub fn execute_plan_named_with_expert_sources(
    plan: &mut Plan,
    _named: &[(&str, QuantizedBlock<'_>)],
    expert_sources: Option<&BTreeMap<NodeId, ExpertSource<'_>>>,
) -> Result<Evaluated, BackendError> {
    execute_plan_named_with_resident_names(plan, _named, None, expert_sources)
}

/// Executes a named plan while allowing immutable model inputs to remain on
/// the device between calls. `resident_names` contains only caller-owned bytes
/// whose contents are immutable for the plan's lifetime.
// leading underscore on `expert_sources`: same shape as `_named` and
// `_resident_names` above -- with every backend feature off, only the
// never-pattern arm survives cfg-stripping and it never reads the table.
pub fn execute_plan_named_with_resident_names(
    plan: &mut Plan,
    _named: &[(&str, QuantizedBlock<'_>)],
    _resident_names: Option<&BTreeSet<&str>>,
    _expert_sources: Option<&BTreeMap<NodeId, ExpertSource<'_>>>,
) -> Result<Evaluated, BackendError> {
    match plan {
        #[cfg(feature = "cpu")]
        Plan::Cpu(cpu_plan) => execute_plan_named_cpu(cpu_plan, _named, _expert_sources),
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Plan::Metal(metal_plan) => match _expert_sources {
            Some(sources) if !sources.is_empty() => {
                if let Some(names) = _resident_names {
                    metal_plan.mark_resident(names);
                }
                Ok(metal::execute_plan_named_with_expert_sources(
                    metal_plan, _named, sources,
                )?)
            }
            _ => execute_plan_named_metal(metal_plan, _named, _resident_names),
        },
        #[cfg(feature = "wgpu-backend")]
        Plan::Wgpu(wgpu_plan) => {
            reject_gpu_expert_sources("wgpu", _expert_sources)?;
            execute_plan_named_wgpu(wgpu_plan, _named)
        }
        #[cfg(feature = "cuda-driver")]
        Plan::Cuda(cuda_plan) => {
            reject_gpu_expert_sources("cuda", _expert_sources)?;
            Ok(cuda_plan
                .execute_named(_named, _resident_names)
                .map_err(map_cuda_configuration_error)?)
        }
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(rocm_plan) => {
            reject_gpu_expert_sources("hip", _expert_sources)?;
            Ok(rocm_plan
                .execute_named(_named, _resident_names)
                .map_err(map_cuda_configuration_error)?)
        }
        // `Plan` is uninhabited with every backend feature off; `*plan {}`
        // is the never-pattern proof of that rather than a runtime `todo!`.
        #[cfg(not(any(
            feature = "cpu",
            all(feature = "metal", target_os = "macos"),
            feature = "wgpu-backend",
            feature = "cuda-driver"
        )))]
        _ => match *plan {},
    }
}

#[cfg(any(feature = "wgpu-backend", feature = "cuda-driver", test))]
fn reject_gpu_expert_sources(
    backend: &'static str,
    expert_sources: Option<&BTreeMap<NodeId, ExpertSource<'_>>>,
) -> Result<(), BackendError> {
    let source_count = expert_sources.map_or(0, BTreeMap::len);
    if source_count == 0 {
        return Ok(());
    }
    Err(BackendError::ExpertSourcesUnsupported {
        backend,
        source_count,
    })
}

/// Classifies every named block bound to one of `resident_names` as data
/// that never changes across calls, so the macOS `Plan::Metal` driver may cache and
/// reuse its device buffer instead of re-copying it every call — see
/// `metal::Plan::mark_resident`'s own doc for the full mechanism and the
/// soundness argument for why this needs a caller-supplied name set rather
/// than being inferred from bytes alone. A no-op on [`Plan::Cpu`]: the CPU
/// evaluator has no device buffer to cache — that no-op is the match arm
/// below (`Plan::Cpu(_) => {}`), by construction, not this parameter being
/// dropped at the signature.
// `resident_names` is genuinely read by the metal arm below and genuinely
// unread in a `cpu`-only build with `metal` cfg'd out (no such arm exists
// there at all) -- the cfg_attr states that per-build fact directly instead
// of leaving a permanent leading-underscore that reads as "always discarded".
#[cfg_attr(
    not(all(feature = "metal", target_os = "macos")),
    allow(
        unused_variables,
        reason = "only the metal arm below reads this in this build"
    )
)]
pub fn mark_resident(plan: &mut Plan, resident_names: &std::collections::BTreeSet<&str>) {
    match plan {
        #[cfg(feature = "cpu")]
        Plan::Cpu(_) => {}
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Plan::Metal(metal_plan) => metal_plan.mark_resident(resident_names),
        // v1's `wgpu_driver::WgpuPlan` re-uploads every block on every
        // `execute_plan` call -- see that module's own doc for why residency
        // caching is out of v1 scope.
        #[cfg(feature = "wgpu-backend")]
        Plan::Wgpu(_) => {}
        #[cfg(feature = "cuda-driver")]
        Plan::Cuda(cuda_plan) => cuda_plan.mark_resident(resident_names),
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(rocm_plan) => rocm_plan.mark_resident(resident_names),
        // `Plan` is uninhabited with every backend feature off; `*plan {}`
        // is the never-pattern proof of that rather than a runtime `todo!`.
        #[cfg(not(any(
            feature = "cpu",
            all(feature = "metal", target_os = "macos"),
            feature = "wgpu-backend",
            feature = "cuda-driver"
        )))]
        _ => match *plan {},
    }
}

#[cfg_attr(
    not(all(feature = "metal", target_os = "macos")),
    allow(
        unused_variables,
        reason = "only the metal arm below reads this in this build"
    )
)]
pub fn mark_plan_time_constants_resident(plan: &mut Plan) {
    match plan {
        #[cfg(feature = "cpu")]
        Plan::Cpu(_) => {}
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Plan::Metal(metal_plan) => metal_plan.mark_plan_time_constants_resident(),
        #[cfg(feature = "wgpu-backend")]
        Plan::Wgpu(_) => {}
        #[cfg(feature = "cuda-driver")]
        Plan::Cuda(_) => {}
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(_) => {}
        #[cfg(not(any(
            feature = "cpu",
            all(feature = "metal", target_os = "macos"),
            feature = "wgpu-backend",
            feature = "cuda-driver"
        )))]
        _ => match *plan {},
    }
}

/// Returns the physical output-slot bytes retained by a resolved plan's
/// Metal arena. Other backends have no persistent device arena and return
/// zero; the caller uses this only for an allocation census.
#[must_use]
pub fn plan_arena_allocated_bytes(plan: &Plan) -> usize {
    match plan {
        #[cfg(feature = "cpu")]
        Plan::Cpu(_) => 0,
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Plan::Metal(metal_plan) => metal_plan.arena_allocated_bytes().unwrap_or(0),
        #[cfg(feature = "wgpu-backend")]
        Plan::Wgpu(_) => 0,
        #[cfg(feature = "cuda-driver")]
        Plan::Cuda(_) => 0,
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(_) => 0,
        #[cfg(not(any(
            feature = "cpu",
            all(feature = "metal", target_os = "macos"),
            feature = "wgpu-backend",
            feature = "cuda-driver"
        )))]
        _ => match *plan {},
    }
}

/// Narrows [`metal::MathMode`] on [`Plan::Metal`] -- see that type's own doc
/// for the measured rationale (`proxima-tensor/docs/discipline.md` ROW
/// 296/297) and [`metal::Plan::set_math_mode`]'s own doc for why this can
/// now fail (a `math_mode` needing a permission the plan's bound
/// [`NumericPolicy`] does not grant). A no-op `Ok(())` on every other arm:
/// `Plan::Cpu`'s interpreter has no `MTLCompileOptions` to set, and v1's
/// `wgpu_driver::WgpuPlan` has no analogous knob. Gated on `metal`+macos
/// (unlike [`mark_resident`]) because its own parameter,
/// [`metal::MathMode`], only exists in that build.
///
/// # Errors
/// [`metal::MetalError::NumericPolicyMismatch`] when `math_mode` needs a
/// permission the plan's bound policy does not grant.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn set_math_mode(plan: &mut Plan, math_mode: metal::MathMode) -> Result<(), metal::MetalError> {
    match plan {
        #[cfg(feature = "cpu")]
        Plan::Cpu(_) => Ok(()),
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Plan::Metal(metal_plan) => metal_plan.set_math_mode(math_mode),
        #[cfg(feature = "wgpu-backend")]
        Plan::Wgpu(_) => Ok(()),
        #[cfg(feature = "cuda-driver")]
        Plan::Cuda(_) => Ok(()),
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(_) => Ok(()),
        #[cfg(not(any(
            feature = "cpu",
            all(feature = "metal", target_os = "macos"),
            feature = "wgpu-backend",
            feature = "cuda-driver"
        )))]
        _ => match *plan {},
    }
}

/// Moves a cached plan to `symbols` in place when only the key range of its
/// fused cached-attention ops changes -- [`metal::Plan::refit_symbols`]'s own
/// doc has the contract. `Ok(false)` on every other arm: `Plan::Cpu` keeps
/// the symbols it was planned at and re-binds per call, and v1's
/// `wgpu_driver::WgpuPlan`/`CudaPlan` carry no refit, so the caller builds a
/// fresh plan exactly as before.
///
/// # Errors
/// [`metal::MetalError`] when shape inference or kernel resolution fails at
/// `symbols`; the plan is unchanged.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn refit_symbols(plan: &mut Plan, symbols: &[u64]) -> Result<bool, metal::MetalError> {
    match plan {
        #[cfg(feature = "cpu")]
        Plan::Cpu(_) => Ok(false),
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Plan::Metal(metal_plan) => metal_plan.refit_symbols(symbols),
        #[cfg(feature = "wgpu-backend")]
        Plan::Wgpu(_) => Ok(false),
        #[cfg(feature = "cuda-driver")]
        Plan::Cuda(_) => Ok(false),
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(_) => Ok(false),
        #[cfg(not(any(
            feature = "cpu",
            all(feature = "metal", target_os = "macos"),
            feature = "wgpu-backend",
            feature = "cuda-driver"
        )))]
        _ => match *plan {},
    }
}

/// Moves a cached [`Plan::Cuda`] to `symbols` in place -- [`cuda_driver::CudaPlan::refit_symbols`]'s
/// own doc has the contract. `Ok(false)` on every other arm, so the caller
/// builds a fresh plan.
///
/// # Errors
/// [`BackendError::Cuda`] when shape inference or kernel emission fails at `symbols`.
#[cfg(feature = "cuda-driver")]
pub fn refit_cuda_symbols(
    plan: &mut Plan,
    symbols: &[u64],
    numeric_policy: NumericPolicy,
) -> Result<bool, BackendError> {
    match plan {
        Plan::Cuda(cuda_plan) => Ok(cuda_plan.refit_symbols(symbols, numeric_policy)?),
        Plan::Rocm(rocm_plan) => Ok(rocm_plan.refit_symbols(symbols, numeric_policy)?),
        #[allow(unreachable_patterns)]
        _ => Ok(false),
    }
}

/// Cumulative `[refit calls, ops re-emitted, ops reused, ops repacked, row repacks]` of a
/// [`Plan::Cuda`]; `None` on every other arm. See
/// [`cuda_driver::CudaPlan::refit_counters`].
#[cfg(feature = "cuda-driver")]
#[must_use]
pub fn cuda_refit_counters(plan: &Plan) -> Option<[u64; 5]> {
    match plan {
        Plan::Cuda(cuda_plan) => Some(cuda_plan.refit_counters()),
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(rocm_plan) => Some(rocm_plan.refit_counters()),
        // only reachable while a variant this arm is not naming exists
        #[cfg(any(
            all(feature = "metal", target_os = "macos"),
            feature = "cpu",
            feature = "wgpu-backend"
        ))]
        _ => None,
    }
}

/// Kernel identities of a CUDA plan, one per emitted kernel, or `None` for
/// every other arm. The CUDA entry for a fused cached attention carries the
/// `omega_cuda_cached_attention_` prefix, so a test can assert the fused form
/// was actually emitted rather than a silent fallback to the unfused chain.
#[cfg(feature = "cuda-driver")]
#[must_use]
pub fn cuda_replace_kernel_source(plan: &mut Plan, position: usize, source: String) -> bool {
    match plan {
        Plan::Cuda(cuda_plan) => cuda_plan.replace_kernel_source(position, source),
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(rocm_plan) => rocm_plan.replace_kernel_source(position, source),
        // only reachable while a variant this arm is not naming exists
        #[cfg(any(
            all(feature = "metal", target_os = "macos"),
            feature = "cpu",
            feature = "wgpu-backend"
        ))]
        _ => false,
    }
}

#[cfg(feature = "cuda-driver")]
#[must_use]
pub fn cuda_kernel_launches(plan: &Plan) -> Option<Vec<String>> {
    match plan {
        Plan::Cuda(cuda_plan) => Some(cuda_plan.kernel_launches()),
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(rocm_plan) => Some(rocm_plan.kernel_launches()),
        // only reachable while a variant this arm is not naming exists
        #[cfg(any(
            all(feature = "metal", target_os = "macos"),
            feature = "cpu",
            feature = "wgpu-backend"
        ))]
        _ => None,
    }
}

#[cfg(feature = "cuda-driver")]
#[must_use]
pub fn cuda_kernel_identities(plan: &Plan) -> Option<Vec<String>> {
    match plan {
        Plan::Cuda(cuda_plan) => Some(cuda_plan.kernel_identities()),
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(rocm_plan) => Some(rocm_plan.kernel_identities()),
        // only reachable while a variant this arm is not naming exists
        #[cfg(any(
            all(feature = "metal", target_os = "macos"),
            feature = "cpu",
            feature = "wgpu-backend"
        ))]
        _ => None,
    }
}

/// Whether a plan may bind its cached K/V range padded to a bucket: true only when every
/// reader of an input `is_kv_input` accepts is a fused `CachedAttention`, whose runtime
/// bound excludes the pad rows. A plan with any other reader of those inputs (an unfused
/// attention chain would score zero pad rows into its softmax) is `false`, as is every arm
/// that never renders the fused op. CUDA, Metal and HIP all answer with
/// [`proxima_tensor::bind::kv_read_only_by_fused_attention`] over their own bound graph;
/// HIP's graph has no fused reader because its target does not grant the form.
#[must_use]
pub fn plan_pads_kv(plan: &Plan, is_kv_input: impl Fn(&str) -> bool) -> bool {
    match plan {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Plan::Metal(metal_plan) => metal_plan.pads_kv_safely(is_kv_input),
        #[cfg(feature = "cuda-driver")]
        Plan::Cuda(cuda_plan) => cuda_plan.pads_kv_safely(is_kv_input),
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(rocm_plan) => rocm_plan.pads_kv_safely(is_kv_input),
        // only reachable while a variant this arm is not naming exists
        #[cfg(any(feature = "cpu", feature = "wgpu-backend"))]
        _ => {
            let _ = is_kv_input;
            false
        }
        // no backend feature: Plan has no variants, so no plan can reach here
        #[cfg(not(any(
            feature = "cpu",
            all(feature = "metal", target_os = "macos"),
            feature = "wgpu-backend",
            feature = "cuda-driver"
        )))]
        _ => {
            let _ = is_kv_input;
            match *plan {}
        }
    }
}

/// [`plan_pads_kv`]'s answer for `driver` at `program`/`symbols`, decided before any plan
/// exists. Shapes are inferred and the program's readers are matched against the driver's
/// own [`device_facts`]: no backend plan is built and no kernel is compiled, so the probe
/// cannot build a CUDA plan for a HIP call; it opens the device the plan would open.
///
/// # Errors
/// [`BackendError`] when shape inference or the effective-output rewrite fails at `symbols`.
#[cfg(feature = "std")]
pub fn probe_pads_kv(
    driver: GpuDriver,
    policy: KvPaddingPolicy,
    program: &[Op],
    symbols: &[u64],
    outputs: &[NodeId],
    numeric_policy: NumericPolicy,
    is_kv_input: impl Fn(&str) -> bool,
) -> Result<bool, BackendError> {
    match policy {
        KvPaddingPolicy::Exact => Ok(false),
        KvPaddingPolicy::Padded => Ok(true),
        KvPaddingPolicy::Auto => {
            let facts = device_facts(driver, None)?;
            Ok(proxima_tensor::cpu::probe_kv_padding_for(
                program,
                &proxima_tensor::bind::shapes_at(program, symbols, None)?,
                outputs,
                crate::bind_plan::binding_policy(numeric_policy, &facts),
                &facts,
                is_kv_input,
            )?)
        }
    }
}

/// Registers the page-aligned, process-lifetime mapping backing a loaded
/// checkpoint's tensor bytes -- see `metal::register_checkpoint_mapping`'s
/// own doc for the mechanism this feeds. A no-op unless the Metal backend is
/// compiled in: the CPU evaluator has no device buffer to address by offset,
/// and v1's wgpu driver re-uploads every block every call regardless (see
/// [`mark_resident`]'s own doc for that same scoping).
#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn register_checkpoint_mapping(bytes: &[u8]) {
    metal::register_checkpoint_mapping(bytes);
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
pub fn register_checkpoint_mapping(_bytes: &[u8]) {}

/// The byte alignment a weight tensor must start on, in a mapping whose base
/// is aligned the same way, for the backend to bind it without a copy: the
/// page size Metal's no-copy gate (`is_page_aligned`) tests. Backends with no
/// no-copy path report `1`, which asks a writer for no padding. Feed it to
/// `proxima_safetensors::write_complete_aligned`.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[must_use]
pub fn no_copy_alignment() -> usize {
    metal::page_size()
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
#[must_use]
pub fn no_copy_alignment() -> usize {
    1
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn register_expert_mapping(bytes: &[u8]) {
    metal::register_expert_mapping(bytes);
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
pub fn register_expert_mapping(_bytes: &[u8]) {}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn clear_expert_source_cache() {
    metal::clear_expert_source_cache();
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
pub fn clear_expert_source_cache() {}

/// Evicts a dropped checkpoint's own resident weight names from the Metal
/// driver's device-buffer caches -- see [`metal::release_resident_names`]'s
/// own doc for the mechanism and why it evicts by name rather than
/// clearing every cached entry. A no-op unless the Metal backend is
/// compiled in, matching every other Metal-only knob in this module
/// ([`mark_resident`], [`register_checkpoint_mapping`]).
///
/// This is the one release every owner of host bytes calls: each CUDA and HIP
/// driver's resident ledger ([`crate::resident_identity::ResidentLedger::advance_names`])
/// advances the name's owner generation and evicts its cached buffer in one
/// step, so a name rebound to new bytes can never be served from the old
/// upload.
pub fn release_resident_names<'name>(names: impl IntoIterator<Item = &'name str>) {
    evict_resident_names(names);
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn evict_resident_names<'name>(names: impl IntoIterator<Item = &'name str>) {
    metal::release_resident_names(names);
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
#[cfg_attr(
    not(feature = "cuda-driver"),
    allow(
        unused_variables,
        reason = "only the cuda arm below reads this in this build"
    )
)]
fn evict_resident_names<'name>(names: impl IntoIterator<Item = &'name str>) {
    #[cfg(feature = "cuda-driver")]
    {
        let names: Vec<&str> = names.into_iter().collect();
        if let Some(Ok(driver)) = CUDA_DRIVER.get() {
            driver.release_resident_names(names.iter().copied());
        }
        crate::backend::hip::shared::release_resident_names(&names);
    }
}

/// Evicts the CUDA driver's resident device buffers whose host blocks lie in
/// these host address ranges -- see
/// [`CudaDriver::release_resident_ranges`] for why the owner of the host
/// bytes must call this when it frees them. A no-op unless the CUDA driver
/// is compiled in and was initialized.
#[cfg(feature = "cuda-driver")]
pub fn release_resident_ranges(ranges: &[Range<usize>]) {
    if let Some(Ok(driver)) = CUDA_DRIVER.get() {
        driver.release_resident_ranges(ranges);
    }
}

#[cfg(not(feature = "cuda-driver"))]
pub fn release_resident_ranges(_ranges: &[Range<usize>]) {}

/// Number of host blocks holding a cached CUDA resident device buffer, or
/// `None` when the CUDA driver was never initialized.
#[cfg(feature = "cuda-driver")]
#[must_use]
pub fn cuda_resident_buffer_count() -> Option<usize> {
    match CUDA_DRIVER.get() {
        Some(Ok(driver)) => Some(driver.resident_buffer_count()),
        _ => None,
    }
}

/// Unregisters the checkpoint mapping [`register_checkpoint_mapping`]
/// installed for `bytes` -- see [`metal::unregister_checkpoint_mapping`]'s
/// own doc for why this is safe to call unconditionally at drop time even
/// when a later model already superseded the mapping. A no-op unless the
/// Metal backend is compiled in, matching [`register_checkpoint_mapping`]
/// above.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn unregister_checkpoint_mapping(bytes: &[u8]) {
    metal::unregister_checkpoint_mapping(bytes);
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
pub fn unregister_checkpoint_mapping(_bytes: &[u8]) {}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn unregister_expert_mapping(bytes: &[u8]) {
    metal::unregister_expert_mapping(bytes);
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
pub fn unregister_expert_mapping(_bytes: &[u8]) {}

#[cfg(feature = "cpu")]
fn plan_named_cpu(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'_>)],
    outputs: &[NodeId],
    numeric_policy: NumericPolicy,
) -> Result<CpuPlan, BackendError> {
    // fails fast on an unresolvable name here, mirroring `metal::plan_named`'s
    // own eager check, even though the CPU evaluator itself re-resolves names
    // on every `execute_plan_named` call (it has no persistent bind step to
    // cache into).
    for node in proxima_tensor::block_node_ids(program) {
        let name = program[node.0 as usize]
            .name()
            .ok_or(proxima_tensor::error::TensorError::UnnamedInput(node))?;
        if !name.contains("_exps.weight") && !named.iter().any(|(candidate, _)| *candidate == name)
        {
            return Err(BackendError::Tensor(
                proxima_tensor::error::TensorError::UnboundInputName(name.to_owned()),
            ));
        }
    }
    Ok(CpuPlan {
        program: program.to_vec(),
        symbols: symbols.to_vec(),
        outputs: outputs.to_vec(),
        free_buffers: BufferPools::default(),
        validated_weight_nodes: None,
        step: cpu_step_plan(NumericPolicy::bit_exact().with_activation_quantization(true)),
        execution_config: (numeric_policy != NumericPolicy::default()).then(|| {
            TensorExecutionConfig::builder()
                .numeric(numeric_policy)
                .build()
        }),
        input_contract: Vec::new(),
        bind_memo: None,
    })
}

/// [`plan_named_cpu`]'s exact-activation counterpart -- the ONLY
/// difference is the plan's numeric policy, which leaves activation quantization off so
/// `lower` writes no quantized activation dot. A sibling function
/// rather
/// than a parameter on [`plan_named_cpu`] itself so every one of that
/// function's existing callers (`plan_named`'s `Engine::Cpu` arm) is
/// untouched.
#[cfg(feature = "cpu")]
fn plan_named_cpu_exact(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'_>)],
    outputs: &[NodeId],
    flash_narrowing: bool,
) -> Result<CpuPlan, BackendError> {
    resolve_named_blocks(program, named)?;
    Ok(CpuPlan {
        program: program.to_vec(),
        symbols: symbols.to_vec(),
        outputs: outputs.to_vec(),
        free_buffers: BufferPools::default(),
        validated_weight_nodes: None,
        step: cpu_step_plan(NumericPolicy::bit_exact().with_flash_narrowing(flash_narrowing)),
        execution_config: None,
        input_contract: Vec::new(),
        bind_memo: None,
    })
}

/// [`plan_named`]'s exact-CPU-activation counterpart: identical for every
/// `Engine::Gpu` driver (Metal's own kernels are already exact -- see
/// `proxima_tensor::cpu::evaluate_quantized_exact`'s own doc), and routes
/// `Engine::Cpu` through `plan_named_cpu_exact` instead of
/// `plan_named_cpu`. The seam a cross-backend parity harness
/// (`proxima-model-interop`'s quality harness) uses to build a CPU
/// reference that carries the SAME zero activation-quantization error
/// Metal's kernels do, instead of the `q{4,5,6}k-int8-dot` fast path's own
/// ~1e-3 relative error.
///
/// # Errors
/// Same as [`plan_named`].
pub fn plan_named_exact(
    engine: Engine,
    gpu_driver: Option<GpuDriver>,
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'_>)],
    outputs: &[NodeId],
    numeric_policy: NumericPolicy,
) -> Result<Plan, BackendError> {
    plan_named_exact_submitted(
        engine,
        gpu_driver,
        (program, symbols, named, outputs),
        numeric_policy,
        Submission::default(),
    )
}

/// [`plan_named_exact`] with the [`Submission`] the plan is created with.
///
/// # Errors
/// Same as [`plan_named`].
pub fn plan_named_exact_submitted(
    engine: Engine,
    gpu_driver: Option<GpuDriver>,
    (program, symbols, named, outputs): PlanInputs<'_>,
    numeric_policy: NumericPolicy,
    submission: Submission,
) -> Result<Plan, BackendError> {
    plan_driver_named(
        Driver::named(engine, gpu_driver)?,
        (program, symbols, named, outputs),
        numeric_policy,
        true,
        submission,
    )
}

/// The one memoized bind-and-lower the CPU plan's executes and its identity both read: a key
/// match returns what the stage returned for these exact inputs; only Ok is kept.
#[cfg(feature = "cpu")]
// the memo is the binder's own four arguments plus its two results; see `CpuPlan::bind_memo`
#[allow(clippy::type_complexity)]
fn memoized_cpu_bind(
    memo: &mut Option<(
        Vec<u64>,
        Vec<NodeId>,
        StepOptions,
        LeafFormats,
        Vec<BoundOp>,
        Shapes,
    )>,
    program: &[Op],
    symbols: &[u64],
    request: (&[NodeId], StepOptions, &LeafFormats),
    template: Option<&proxima_tensor::bind::SymbolsTemplate>,
) -> Result<(Vec<BoundOp>, Shapes), proxima_tensor::TensorError> {
    let (outputs, options, formats) = request;
    if let Some((memo_symbols, memo_outputs, memo_options, memo_formats, ops, shapes)) =
        memo.as_ref()
        && memo_symbols == symbols
        && memo_outputs == outputs
        && *memo_options == options
        && memo_formats == formats
    {
        return Ok((ops.clone(), shapes.clone()));
    }
    let (ops, shapes) = cpu_step_binder(program, symbols, outputs, options, formats, template)?;
    *memo = Some((
        symbols.to_vec(),
        outputs.to_vec(),
        options,
        formats.clone(),
        ops.clone(),
        shapes.clone(),
    ));
    Ok((ops, shapes))
}

#[cfg(feature = "cpu")]
impl CpuPlan {
    /// Takes the program the entry lowered into the plan's memo, keyed as [`memoized_cpu_bind`]
    /// keys it, so the first execute binds nothing. Only a plan that binds through the memo takes
    /// it, and only a lowering of the plan's own program: a narrowed copy or a refused front
    /// leaves the memo empty and the first execute binds, as it always did.
    ///
    /// A step-plan (no execution config) hands the same lowering to its [`CpuStepPlan`]: the front
    /// bound under `numeric_policy`, and the step takes it only when its own bind options equal
    /// that; otherwise the step binds on its first execute.
    fn seeded(mut self, front: Option<Front<'_>>, numeric_policy: NumericPolicy) -> Self {
        let Some((_, Ok((Cow::Borrowed(_), (bound, shapes, outputs, formats))))) = front else {
            return self;
        };
        let Some(config) = &self.execution_config else {
            let options = StepOptions {
                fuse_cached_attention: true,
                allow_fusion: true,
                numeric_policy,
            };
            let step = self.step;
            self.step = step.with_bound(
                &self.symbols,
                (shapes, outputs, options, formats, bound.resolved),
            );
            return self;
        };
        let options = StepOptions {
            fuse_cached_attention: true,
            allow_fusion: config.allow_fusion,
            numeric_policy: Driver::Cpu.under(config.numeric, config.exact_activations),
        };
        self.bind_memo = Some((
            self.symbols.clone(),
            outputs,
            options,
            formats,
            bound.resolved,
            shapes,
        ));
        self
    }

    /// The program this plan's configured executes run, bound through the same memo and key
    /// they use, so a later execute is a hit. `None` for a step-plan (no execution config):
    /// that plan binds inside its own step on first execute and exposes no ops before then.
    fn lowered_ops(
        &mut self,
        named: &[(&str, QuantizedBlock<'_>)],
    ) -> Result<Option<Vec<BoundOp>>, BackendError> {
        let Some(config) = &self.execution_config else {
            return Ok(None);
        };
        let blocks = resolve_named_blocks(&self.program, named)?;
        let plan_shapes = match &self.bind_memo {
            Some((.., memo_shapes)) => memo_shapes.clone(),
            None => crate::bind_plan::shapes_at(&self.program, &self.symbols, None)?,
        };
        let (_, outputs, formats) = proxima_tensor::cpu::step_bind_request(
            &self.program,
            &plan_shapes,
            &blocks,
            &self.outputs,
        )?;
        let options = StepOptions {
            fuse_cached_attention: true,
            allow_fusion: config.allow_fusion,
            numeric_policy: Driver::Cpu.under(config.numeric, config.exact_activations),
        };
        let (ops, _) = memoized_cpu_bind(
            &mut self.bind_memo,
            &self.program,
            &self.symbols,
            (&outputs, options, &formats),
            None,
        )?;
        Ok(Some(ops))
    }
}

#[cfg(feature = "cpu")]
fn execute_plan_named_cpu(
    plan: &mut CpuPlan,
    named: &[(&str, QuantizedBlock<'_>)],
    expert_sources: Option<&BTreeMap<NodeId, ExpertSource<'_>>>,
) -> Result<Evaluated, BackendError> {
    let evaluated = if let Some(config) = &plan.execution_config {
        validate_input_contract(&plan.program, named, &plan.input_contract)?;
        let memo = &mut plan.bind_memo;
        let memoized_binder =
            |program: &[Op],
             symbols: &[u64],
             outputs: &[NodeId],
             options: StepOptions,
             formats: &LeafFormats,
             template: Option<&proxima_tensor::bind::SymbolsTemplate>| {
                memoized_cpu_bind(
                    memo,
                    program,
                    symbols,
                    (outputs, options, formats),
                    template,
                )
            };
        evaluate_quantized_named_with_config(
            &plan.program,
            &plan.symbols,
            named,
            &plan.outputs,
            (&mut plan.free_buffers, &mut plan.validated_weight_nodes),
            expert_sources,
            config,
            memoized_binder,
        )?
    } else {
        plan.step.execute(
            (&plan.program, 0),
            (&plan.symbols, &plan.outputs),
            named,
            &mut plan.free_buffers,
            expert_sources,
        )?
    };
    Ok(evaluated)
}

/// Moves a cached [`Plan::Cpu`] to `symbols`; the next execute patches only the bound
/// ops those symbols reach instead of binding the whole program again. `false` on every
/// other arm, so the caller builds a fresh plan.
#[must_use]
pub fn refit_cpu_symbols(plan: &mut Plan, symbols: &[u64]) -> bool {
    match plan {
        #[cfg(feature = "cpu")]
        Plan::Cpu(cpu_plan) if cpu_plan.execution_config.is_none() => {
            cpu_plan.symbols = symbols.to_vec();
            true
        }
        _ => {
            let _ = symbols;
            false
        }
    }
}

/// Whether `plan` is a [`Plan::Cpu`]: always `false` in a build without the
/// `cpu` feature, where the variant does not exist.
#[must_use]
pub fn is_cpu_plan(plan: &Plan) -> bool {
    #[cfg(feature = "cpu")]
    {
        matches!(plan, Plan::Cpu(_))
    }
    #[cfg(not(feature = "cpu"))]
    {
        let _ = plan;
        false
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn execute_plan_named_metal(
    plan: &mut metal::Plan,
    named: &[(&str, QuantizedBlock<'_>)],
    resident_names: Option<&BTreeSet<&str>>,
) -> Result<Evaluated, BackendError> {
    if let Some(names) = resident_names {
        plan.mark_resident(names);
    }
    let evaluated = metal::execute_plan_named_with_placements(plan, named, &[], &[])
        .map_err(map_metal_configuration_error)?;
    Ok(evaluated)
}

/// The WGSL planning sequence `wgpu_driver`'s public planners run, the same front the entry runs:
/// lower under the adapter's facts ([`lower_front`]), then render and run.
#[cfg(feature = "wgpu-backend")]
pub(crate) fn plan_wgpu_blocks(
    program: &[Op],
    symbols: &[u64],
    blocks: &[QuantizedBlock<'_>],
    outputs: &[NodeId],
    numeric_policy: NumericPolicy,
    config: Option<&RuntimeConfig>,
) -> Result<wgpu_driver::WgpuPlan, WgpuError> {
    let front = lower_front(
        GpuDriver::Wgpu,
        config,
        program,
        symbols,
        blocks,
        outputs,
        (numeric_policy, false),
        (None, &[]),
        Submission::default(),
    )
    .map_err(wgpu_facts_error)?;
    plan_wgpu_lowered(blocks, config, front)
}

/// Opens the adapter and hands a lowered program to the WGSL driver, which only renders and runs.
#[cfg(feature = "wgpu-backend")]
fn plan_wgpu_lowered(
    blocks: &[QuantizedBlock<'_>],
    config: Option<&RuntimeConfig>,
    front: Front<'_>,
) -> Result<wgpu_driver::WgpuPlan, WgpuError> {
    let (_, lowered) = front;
    let (adapter, caps) = wgpu_driver::probe_adapter()?;
    let (narrowed, lowered) = lowered?;
    wgpu_driver::plan_lowered(&narrowed, blocks, config, &adapter, caps, lowered)
}

#[cfg(feature = "wgpu-backend")]
fn wgpu_facts_error(error: BackendError) -> WgpuError {
    match error {
        BackendError::Wgpu(inner) => inner,
        other => WgpuError::Driver(other.to_string()),
    }
}

#[cfg(feature = "wgpu-backend")]
pub(crate) fn plan_wgpu_configured(
    config: &RuntimeConfig,
    program: &[Op],
    symbols: &[u64],
    blocks: &[QuantizedBlock<'_>],
    outputs: &[NodeId],
) -> Result<wgpu_driver::WgpuPlan, WgpuError> {
    plan_wgpu_blocks(
        program,
        symbols,
        blocks,
        outputs,
        config.numeric,
        Some(config),
    )
}

#[cfg(feature = "wgpu-backend")]
fn execute_plan_named_wgpu(
    plan: &mut wgpu_driver::WgpuPlan,
    named: &[(&str, QuantizedBlock<'_>)],
) -> Result<Evaluated, BackendError> {
    let evaluated =
        wgpu_driver::execute_plan_named(plan, named).map_err(map_wgpu_configuration_error)?;
    Ok(evaluated)
}

/// The CUDA/HIP planning sequence `CudaDriver`'s public planners run, the same front the entry
/// runs: lower under the opened driver's grant ([`lower_front`], `facts` its runtime's), then
/// validate, render and run.
#[cfg(feature = "cuda-driver")]
pub(crate) fn plan_cuda_blocks<R: GpuRuntime>(
    driver: &CudaDriver<R>,
    facts: &Executes,
    program: &[Op],
    symbols: &[u64],
    outputs: &[NodeId],
    named: &[(&str, QuantizedBlock<'_>)],
    policy: PlanPolicy<'_>,
) -> Result<crate::cuda_driver::DevicePlan<R>, CudaDriverError>
where
    CudaDriverError: From<R::Error> + From<R::BuildError>,
{
    validate_storage(policy.activation_storage)?;
    let blocks =
        resolve_named_blocks(program, named).map_err(|_| CudaDriverError::UnsupportedGraph {
            node: NodeId(0),
            reason: "named input resolution failed",
        })?;
    let numeric = policy
        .config
        .map_or(policy.numeric_policy, |value| value.numeric);
    let (_, lowered) = lower_under(
        facts,
        policy.config,
        program,
        symbols,
        &blocks,
        outputs,
        (numeric, false),
        (policy.activation_storage, &[]),
    )?;
    driver.plan_lowered(program, symbols, &blocks, policy, lowered)
}

/// Hands a program the entry already lowered ([`lower_front`]) to the opened driver, which
/// validates, renders and runs.
#[cfg(feature = "cuda-driver")]
fn plan_cuda_lowered<R: GpuRuntime>(
    driver: &CudaDriver<R>,
    program: &[Op],
    symbols: &[u64],
    blocks: &[QuantizedBlock<'_>],
    policy: PlanPolicy<'_>,
    front: Front<'_>,
) -> Result<crate::cuda_driver::DevicePlan<R>, CudaDriverError>
where
    CudaDriverError: From<R::Error> + From<R::BuildError>,
{
    validate_storage(policy.activation_storage)?;
    let (_, lowered) = front;
    let (_, lowered) = lowered?;
    driver.plan_lowered(program, symbols, blocks, policy, lowered)
}

#[cfg(feature = "cuda-driver")]
static CUDA_DRIVER: OnceLock<Result<CudaDriver, String>> = OnceLock::new();

#[cfg(feature = "cuda-driver")]
fn cuda_driver() -> Result<&'static CudaDriver, BackendError> {
    shared_cuda_driver_ref().map_err(BackendError::Cuda)
}

#[cfg(feature = "cuda-driver")]
fn shared_cuda_driver_ref() -> Result<&'static CudaDriver, CudaDriverError> {
    CUDA_DRIVER
        .get_or_init(|| crate::cuda_driver::CudaDriver::new(0).map_err(|error| error.to_string()))
        .as_ref()
        .map_err(|error| CudaDriverError::Driver(error.clone()))
}

/// A clone of the process-wide CUDA driver the plan path shares, opened on first use.
///
/// The clone shares the driver's context, stream, resident ledger and graph counters (see
/// [`CudaDriver`]'s `Arc` state), so an owner opened over it reports the same activity as the
/// synchronous path. A failed first open is cached as the `String` it rendered to and returned
/// as [`CudaDriverError::Driver`].
///
/// # Errors
/// [`CudaDriverError::Driver`] when the device could not be opened.
#[cfg(feature = "cuda-driver")]
pub fn shared_cuda_driver() -> Result<CudaDriver, CudaDriverError> {
    shared_cuda_driver_ref().cloned()
}

/// Diagnostic counterpart of [`execute_plan_named`], reachable only when a
/// caller already holds a [`Plan::Metal`] -- see [`metal::execute_plan_op_timed`]'s
/// own doc for why this must never replace [`execute_plan_named`] on the
/// serving loop. Returns [`BackendError::NotImplemented`] for any other
/// `Plan` variant rather than panicking: a caller asking this of a CPU plan
/// asked the wrong question, not an unreachable one.
///
/// # Errors
/// Propagates the Metal driver's per-op timing failures; reports a non-Metal
/// plan as [`BackendError::NotImplemented`].
#[cfg(all(feature = "metal", target_os = "macos", feature = "instrument"))]
pub fn execute_plan_named_metal_op_timed(
    plan: &Plan,
    named: &[(&str, QuantizedBlock<'_>)],
    cpu_reference: Option<&std::collections::BTreeMap<NodeId, Vec<f32>>>,
) -> Result<(Evaluated, Vec<metal::OpGpuTiming>), BackendError> {
    match plan {
        Plan::Metal(metal_plan) => Ok(metal::execute_plan_named_op_timed(
            metal_plan,
            named,
            cpu_reference,
        )?),
        #[cfg(feature = "cpu")]
        Plan::Cpu(_) => Err(BackendError::NotImplemented { backend: "cpu" }),
        #[cfg(feature = "wgpu-backend")]
        Plan::Wgpu(_) => Err(BackendError::NotImplemented { backend: "wgpu" }),
        #[cfg(feature = "cuda-driver")]
        Plan::Cuda(_) => Err(BackendError::NotImplemented { backend: "cuda" }),
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(_) => Err(BackendError::NotImplemented { backend: "hip" }),
    }
}

/// Routed-expert counterpart of [`execute_plan_named_metal_op_timed`].
/// The diagnostic preserves the plan's mixed-codec expert substitutions
/// while timing each bound operation independently.
///
/// # Errors
/// Propagates the Metal driver's name-resolution, expert-source, and timing
/// failures; reports a non-Metal plan as [`BackendError::NotImplemented`].
#[cfg(all(feature = "metal", target_os = "macos", feature = "instrument"))]
pub fn execute_plan_named_metal_op_timed_with_expert_sources(
    plan: &Plan,
    named: &[(&str, QuantizedBlock<'_>)],
    expert_sources: &std::collections::BTreeMap<NodeId, proxima_tensor::cpu::ExpertSource<'_>>,
    cpu_reference: Option<&std::collections::BTreeMap<NodeId, Vec<f32>>>,
) -> Result<(Evaluated, Vec<metal::OpGpuTiming>), BackendError> {
    match plan {
        Plan::Metal(metal_plan) => Ok(metal::execute_plan_named_op_timed_with_expert_sources(
            metal_plan,
            named,
            expert_sources,
            cpu_reference,
        )?),
        #[cfg(feature = "cpu")]
        Plan::Cpu(_) => Err(BackendError::NotImplemented { backend: "cpu" }),
        #[cfg(feature = "wgpu-backend")]
        Plan::Wgpu(_) => Err(BackendError::NotImplemented { backend: "wgpu" }),
        #[cfg(feature = "cuda-driver")]
        Plan::Cuda(_) => Err(BackendError::NotImplemented { backend: "cuda" }),
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(_) => Err(BackendError::NotImplemented { backend: "hip" }),
    }
}

/// CUDA counterpart of [`execute_plan_named_metal_op_timed`]: the same launches as
/// [`execute_plan_named_with_resident_names`], each bracketed by CUDA events, returning the one
/// [`crate::OpGpuTiming`] record Metal returns. Diagnostic only; serving never calls it.
///
/// # Errors
/// Propagates the CUDA driver's execution and event-timing failures; reports any non-CUDA plan as
/// [`BackendError::NotImplemented`].
#[cfg(all(feature = "cuda-driver", feature = "instrument"))]
pub fn execute_plan_named_cuda_op_timed(
    plan: &mut Plan,
    named: &[(&str, QuantizedBlock<'_>)],
    resident_names: Option<&BTreeSet<&str>>,
) -> Result<(Evaluated, Vec<crate::OpGpuTiming>), BackendError> {
    match plan {
        Plan::Cuda(cuda_plan) => Ok(cuda_plan
            .execute_named_op_timed(named, resident_names)
            .map_err(map_cuda_configuration_error)?),
        #[allow(unreachable_patterns)]
        _ => Err(BackendError::NotImplemented {
            backend: "non-cuda",
        }),
    }
}

/// Times each op of a plan on the GPU driver that planned it: `execute_plan_named_metal_op_timed`
/// for a [`Plan::Metal`], `execute_plan_named_cuda_op_timed` for a [`Plan::Cuda`], and the one
/// [`crate::OpGpuTiming`] record either returns. A caller that benches a plan built through
/// [`plan_named`] with no driver override names no backend: the platform's default driver
/// ([`GpuDriver::for_target`]) decided it. Diagnostic only; serving never calls it.
///
/// `resident_names` marks caller-owned weights resident on either driver before the launches.
///
/// # Errors
/// Propagates the driver's execution and timing failures; reports a plan of any other driver as
/// [`BackendError::NotImplemented`].
#[cfg(feature = "instrument")]
pub fn execute_plan_named_op_timed(
    plan: &mut Plan,
    _named: &[(&str, QuantizedBlock<'_>)],
    _resident_names: Option<&BTreeSet<&str>>,
) -> Result<(Evaluated, Vec<crate::OpGpuTiming>), BackendError> {
    match plan {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Plan::Metal(metal_plan) => {
            if let Some(names) = _resident_names {
                metal_plan.mark_resident(names);
            }
            Ok(metal::execute_plan_named_op_timed(
                metal_plan, _named, None,
            )?)
        }
        #[cfg(feature = "cuda-driver")]
        Plan::Cuda(cuda_plan) => Ok(cuda_plan
            .execute_named_op_timed(_named, _resident_names)
            .map_err(map_cuda_configuration_error)?),
        #[cfg(feature = "cpu")]
        Plan::Cpu(_) => Err(BackendError::NotImplemented { backend: "cpu" }),
        #[cfg(feature = "wgpu-backend")]
        Plan::Wgpu(_) => Err(BackendError::NotImplemented { backend: "wgpu" }),
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(_) => Err(BackendError::NotImplemented { backend: "hip" }),
    }
}

/// Keeps the listed `(state input, state output)` pairs on the device across
/// [`execute_plan_named_with_resident_names`] calls of a [`Plan::Cuda`]. Returns
/// whether the plan carries them; every other backend returns `false`.
#[cfg(feature = "cuda-driver")]
pub fn carry_cuda_state(plan: &mut Plan, pairs: &[(NodeId, NodeId)]) -> bool {
    match plan {
        Plan::Cuda(cuda_plan) => cuda_plan.carry_state(pairs),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Keeps each `(cache input, new-rows output, cache format)` triple's cache on the device of a
/// [`Plan::Cuda`], encoding every call's output rows into it there in the cache's format;
/// `cached_rows` is the valid row count of the host block at the first upload. Returns whether
/// the plan carries them; every other backend returns `false`.
#[cfg(feature = "cuda-driver")]
pub fn carry_cuda_rows(
    plan: &mut Plan,
    pairs: &[(NodeId, NodeId, NumericFormat)],
    cached_rows: u64,
) -> bool {
    match plan {
        Plan::Cuda(cuda_plan) => cuda_plan.carry_rows(pairs, cached_rows),
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(rocm_plan) => rocm_plan.carry_rows(pairs, cached_rows),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Reads the valid rows of every device-resident appended cache of a [`Plan::Cuda`] back to
/// the host, keyed by the cache INPUT node.
///
/// # Errors
/// A device read failure.
#[cfg(feature = "cuda-driver")]
pub fn drain_cuda_appended_rows(plan: &mut Plan) -> Result<Vec<(NodeId, Vec<f32>)>, BackendError> {
    match plan {
        Plan::Cuda(cuda_plan) => Ok(cuda_plan.drain_appended_rows()?),
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(rocm_plan) => Ok(rocm_plan.drain_appended_rows()?),
        // only reachable while a variant this arm is not naming exists
        #[cfg(any(
            all(feature = "metal", target_os = "macos"),
            feature = "cpu",
            feature = "wgpu-backend"
        ))]
        _ => Ok(Vec::new()),
    }
}

/// The verify step kept `kept` of the rows it appended to the carried caches of a [`Plan::Cuda`];
/// the rest are dropped by moving the valid-row count back, with no device copy.
///
/// # Errors
/// The kv carry state machine rejected the acceptance.
#[cfg(feature = "cuda-driver")]
pub fn accept_cuda_rows(plan: &mut Plan, kept: u64) -> Result<(), BackendError> {
    match plan {
        Plan::Cuda(cuda_plan) => cuda_plan.accept_rows(kept)?,
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(rocm_plan) => rocm_plan.accept_rows(kept)?,
        // only reachable while a variant this arm is not naming exists
        #[cfg(any(
            all(feature = "metal", target_os = "macos"),
            feature = "cpu",
            feature = "wgpu-backend"
        ))]
        _ => {}
    }
    Ok(())
}

/// Hands a [`Plan::Cuda`]'s device-carried state to the driver before the plan
/// is evicted, so the plan that replaces it adopts the state on the device.
#[cfg(feature = "cuda-driver")]
pub fn park_cuda_carried(plan: &mut Plan) {
    match plan {
        Plan::Cuda(cuda_plan) => cuda_plan.park_carried(),
        #[cfg(feature = "cuda-driver")]
        Plan::Rocm(rocm_plan) => rocm_plan.park_carried(),
        // only reachable while a variant this arm is not naming exists
        #[cfg(any(
            all(feature = "metal", target_os = "macos"),
            feature = "cpu",
            feature = "wgpu-backend"
        ))]
        _ => {}
    }
}

/// Reads the device-carried state of a [`Plan::Cuda`] back to the host, keyed
/// by the output node that produced each value.
///
/// # Errors
/// A device read failure.
#[cfg(feature = "cuda-driver")]
pub fn drain_cuda_carried(plan: &mut Plan) -> Result<Vec<(NodeId, Vec<f32>)>, BackendError> {
    match plan {
        Plan::Cuda(cuda_plan) => Ok(cuda_plan.drain_carried()?),
        Plan::Rocm(rocm_plan) => Ok(rocm_plan.drain_carried()?),
        #[allow(unreachable_patterns)]
        _ => Ok(Vec::new()),
    }
}

/// Set the device-visible prefix of the current checkpoint after host partitioning.
/// Returns true when the device span changed.
pub fn set_checkpoint_prefix(bytes: &[u8], length: usize) -> bool {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    { metal::set_checkpoint_prefix(bytes, length) }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (bytes, length);
        false
    }
}

/// Carried state bytes that crossed PCIe in either direction; `None` off CUDA.
#[cfg(feature = "cuda-driver")]
#[must_use]
pub fn cuda_carried_host_bytes(plan: &Plan) -> Option<u64> {
    match plan {
        Plan::Cuda(cuda_plan) => Some(cuda_plan.carried_host_bytes()),
        Plan::Rocm(rocm_plan) => Some(rocm_plan.carried_host_bytes()),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

#[cfg(feature = "cpu")]
mod typed_feeds;
#[cfg(feature = "cpu")]
pub use typed_feeds::execute_plan_named_typed;

#[cfg(all(test, feature = "cpu"))]
// hand-built fixtures: an expect failure IS the test failing, same as `mod tests` below.
#[allow(clippy::expect_used)]
mod programmable_tests;

#[cfg(all(test, feature = "cpu"))]
// hand-built fixtures: an expect failure IS the test failing, same as `mod tests` below.
#[allow(clippy::expect_used)]
mod typed_tests;

#[cfg(all(test, feature = "metal", target_os = "macos"))]
// hand-built fixtures: an expect failure IS the test failing, same as `mod tests` below.
#[allow(clippy::expect_used)]
mod attention_sink_tests;

#[cfg(test)]
// test fixtures below are hand-built to succeed; an expect/unwrap failure IS
// the test failing, same convention as every `omega/tests/*.rs` file.
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;

    use proxima_numeric::NumericFormat;
    #[cfg(all(feature = "metal", target_os = "macos"))]
    use proxima_numeric::{DType, NumericPolicy};
    use proxima_tensor::NodeId;
    use proxima_tensor::cpu::ExpertSource;
    #[cfg(all(feature = "metal", target_os = "macos"))]
    use proxima_tensor::{Extent, IndexMap, ScalarOp, append, projection};
    #[cfg(any(feature = "cpu", all(feature = "metal", target_os = "macos")))]
    use proxima_tensor::{Op, QuantizedBlock};

    #[cfg(all(feature = "metal", target_os = "macos"))]
    use super::MetalError;
    use super::{BackendError, Engine, GpuDriver};
    use crate::config::KvPaddingPolicy;
    #[cfg(any(
        all(feature = "cuda-driver", feature = "cached-attention-streaming"),
        all(feature = "cpu", feature = "instrument")
    ))]
    use crate::config::RuntimeConfig;

    #[test]
    fn metal_admits_exactly_what_the_msl_classifier_reads() {
        for key in &NumericFormat::ALL {
            for value in &NumericFormat::ALL {
                assert_eq!(
                    GpuDriver::Metal.admits_kv_cache(key, value).is_ok(),
                    crate::msl::cached_attention_kv_codecs_for(key, value).is_ok(),
                    "{key:?} key, {value:?} value"
                );
            }
        }
    }

    #[cfg(feature = "cuda-driver")]
    #[test]
    fn cuda_and_hip_admit_what_the_cached_attention_render_reads_and_name_the_refusal() {
        let hip = GpuDriver::Hip {
            wave: None,
            device: 0,
        };
        for driver in [GpuDriver::Cuda, hip] {
            for format in NumericFormat::every() {
                let reads = format.is_identity_of(&NumericFormat::default())
                    || proxima_numeric::FormatCodec::for_format(&format)
                        .is_some_and(|codec| codec.can_encode());
                let format = &format;
                let answer = driver.admits_kv_cache(format, format);
                assert_eq!(answer.is_ok(), reads, "{} {format:?}", driver.name());
                if let Err(message) = answer {
                    assert!(
                        message.contains(driver.name()) && message.contains(&format!("{format:?}")),
                        "{message}"
                    );
                }
            }
        }
    }

    #[test]
    fn kv_padding_policy_resolves_auto_from_the_graph_and_forces_the_overrides() {
        assert!(!KvPaddingPolicy::Auto.resolves(false));
        assert!(KvPaddingPolicy::Auto.resolves(true));
        assert!(KvPaddingPolicy::Padded.resolves(false));
        assert!(!KvPaddingPolicy::Exact.resolves(true));
        assert_eq!(KvPaddingPolicy::default(), KvPaddingPolicy::Auto);
    }

    #[cfg(all(feature = "cuda-driver", feature = "cached-attention-streaming"))]
    #[test]
    fn kv_padding_probe_never_builds_a_cuda_plan_for_a_hip_call() {
        let (program, root, roots) =
            proxima_tensor::spec::gqa_cached_forward_program(32, 16, 24, 4, 2, 4, 2)
                .expect("interleaved fixture builds");
        let mut outputs = vec![root];
        for cache_roots in &roots {
            outputs.extend_from_slice(&[cache_roots.0, cache_roots.1, cache_roots.2]);
        }
        let symbols = [1, 6];
        let policy = proxima_numeric::NumericPolicy::bit_exact();
        let is_kv_input = |name: &str| name.starts_with("kv_cache.");
        let shapes =
            proxima_tensor::bind::shapes_at(&program, &symbols, None).expect("the fixture infers");

        let cpu = proxima_tensor::cpu::probe_kv_padding_for(
            &program,
            &shapes,
            &outputs,
            policy,
            &proxima_tensor::Executes::CPU,
            is_kv_input,
        )
        .expect("the CPU probe infers");
        assert!(cpu, "control: the fixture's kv inputs are read only fused");

        let hip_driver = GpuDriver::from_config(&RuntimeConfig {
            engine: String::from("gpu"),
            gpu_driver: String::from("hip"),
            ..RuntimeConfig::default()
        })
        .expect("hip is an accepted driver")
        .expect("gpu names a driver");
        assert!(matches!(hip_driver, GpuDriver::Hip { .. }));
        let hip = super::probe_pads_kv(
            hip_driver,
            KvPaddingPolicy::Auto,
            &program,
            &symbols,
            &outputs,
            policy,
            is_kv_input,
        );
        if let Ok(pads) = hip {
            assert!(
                !pads,
                "HIP's target does not grant CachedAttention, so it cannot pad"
            );
        }

        let cuda_driver = GpuDriver::from_config(&RuntimeConfig {
            engine: String::from("gpu"),
            gpu_driver: String::from("cuda"),
            ..RuntimeConfig::default()
        })
        .expect("cuda is an accepted driver")
        .expect("gpu names a driver");
        assert_eq!(cuda_driver, GpuDriver::Cuda);
        let cuda = super::probe_pads_kv(
            cuda_driver,
            KvPaddingPolicy::Auto,
            &program,
            &symbols,
            &outputs,
            policy,
            is_kv_input,
        );
        if let Ok(pads) = cuda {
            assert!(pads, "CUDA grants CachedAttention and the graph fuses");
        }
    }

    #[test]
    fn renders_fused_cached_attention_follows_the_grant_of_every_driver() {
        let follows_grant = |driver: GpuDriver| {
            let granted = super::device_facts(driver, None)
                .is_ok_and(|facts| facts.forms.contains(proxima_tensor::Form::CachedAttention));
            assert_eq!(
                driver.renders_fused_cached_attention(),
                granted,
                "{driver:?}"
            );
        };
        follows_grant(GpuDriver::Metal);
        follows_grant(GpuDriver::Wgpu);
        #[cfg(feature = "cuda-driver")]
        {
            follows_grant(GpuDriver::Cuda);
            assert_eq!(
                GpuDriver::Cuda.renders_fused_cached_attention(),
                super::device_facts(GpuDriver::Cuda, None).is_ok()
            );
        }
    }

    #[cfg(any(
        feature = "wgpu-backend",
        feature = "cuda-driver",
        all(feature = "metal", target_os = "macos")
    ))]
    #[test]
    fn the_entry_facts_equal_each_planners_facts() {
        let mut compared = 0usize;
        let mut skipped: Vec<&str> = Vec::new();
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let config = crate::config::RuntimeConfig::default();
            assert_eq!(
                super::device_facts(GpuDriver::Metal, Some(&config)).expect("metal facts"),
                crate::metal::executes_for(&config.emit),
                "metal under config.emit"
            );
            assert_eq!(
                super::device_facts(GpuDriver::Metal, None).expect("metal facts"),
                crate::metal::executes_for(&crate::msl::ambient_knobs()),
                "metal under ambient knobs"
            );
            compared += 2;
        }
        #[cfg(feature = "wgpu-backend")]
        match crate::wgpu_driver::probe_adapter() {
            Ok((_, caps)) => {
                assert_eq!(
                    super::device_facts(GpuDriver::Wgpu, None).expect("wgpu facts"),
                    crate::wgpu_driver::executes_for_caps(&caps),
                    "wgpu under the probed caps"
                );
                compared += 1;
            }
            Err(_) => skipped.push("wgpu: no adapter on this host"),
        }
        #[cfg(feature = "cuda-driver")]
        {
            match super::cuda_driver() {
                Ok(driver) => {
                    use crate::gpu_runtime::GpuRuntime;
                    assert_eq!(
                        super::device_facts(GpuDriver::Cuda, None).expect("cuda facts"),
                        driver.runtime().executes(),
                        "cuda under the opened runtime"
                    );
                    compared += 1;
                }
                Err(_) => skipped.push("cuda: no runtime on this host"),
            }
            let hip = GpuDriver::Hip {
                wave: None,
                device: 0,
            };
            match super::device_facts(hip, None) {
                Ok(facts) => {
                    let config = crate::config::RuntimeConfig::default();
                    let opened = crate::backend::hip::shared::shared_driver(&config, None)
                        .expect("hip opened for the facts");
                    use crate::gpu_runtime::GpuRuntime;
                    assert_eq!(
                        facts,
                        opened.runtime().executes(),
                        "hip under the opened runtime"
                    );
                    compared += 1;
                }
                Err(_) => skipped.push("hip: no runtime on this host"),
            }
        }
        skipped.push("cpu: no GpuDriver value; joins the entry in L4");
        eprintln!("entry facts compared {compared}, skipped {skipped:?}");
        assert!(compared > 0, "no driver was compared; skipped {skipped:?}");
    }

    #[test]
    fn gpu_expert_source_gate_rejects_a_nonempty_substitution_table() {
        let mut sources = BTreeMap::new();
        sources.insert(NodeId(7), ExpertSource::new(&[]));

        assert!(super::reject_gpu_expert_sources("metal", None).is_ok());
        assert!(super::reject_gpu_expert_sources("metal", Some(&BTreeMap::new())).is_ok());
        assert!(matches!(
            super::reject_gpu_expert_sources("metal", Some(&sources)),
            Err(BackendError::ExpertSourcesUnsupported {
                backend: "metal",
                source_count: 1,
            })
        ));
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_plan_rejects_malformed_expert_sources_at_the_public_execution_boundary() {
        let mut program = Vec::new();
        let input = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(1)],
                name: Some("input".into()),
            },
        );
        let output = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: vec![(input, IndexMap::Affine(projection(1, &[0])))],
                name: None,
            },
        );
        let values = [1.0f32];
        let named = [("input", QuantizedBlock::Float32(&values))];
        let mut plan = super::plan_named(
            Engine::Gpu,
            Some(GpuDriver::Metal),
            &program,
            &[],
            &named,
            &[output],
            NumericPolicy::default(),
        )
        .expect("plans the Metal identity program");
        let mut sources = BTreeMap::new();
        sources.insert(input, ExpertSource::new(&[]));

        let error =
            super::execute_plan_named_with_expert_sources(&mut plan, &named, Some(&sources))
                .expect_err("Metal must not silently discard a malformed expert source table");

        assert!(matches!(
            error,
            BackendError::Metal(MetalError::ExpertSourceUnsupported { node, .. }) if node == input
        ));
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn a_cpu_plan_with_a_routed_expert_block_absent_defers_its_lowering_to_execute() {
        let format = NumericFormat::default()
            .to_dtype()
            .expect("the default format names a dtype");
        let mut program = Vec::new();
        let input = proxima_tensor::spec::input_leaf(
            &mut program,
            format,
            vec![proxima_tensor::Extent::Static(2)],
            "input",
        );
        let _routed = proxima_tensor::spec::input_leaf(
            &mut program,
            format,
            vec![proxima_tensor::Extent::Static(2)],
            "blk.0.ffn_gate_exps.weight",
        );
        let output = proxima_tensor::append(
            &mut program,
            proxima_tensor::Op::Elementwise {
                dtype: format,
                body: proxima_tensor::ScalarOp::Negate,
                operands: vec![(
                    input,
                    proxima_tensor::IndexMap::Affine(proxima_tensor::projection(1, &[0])),
                )],
                name: None,
            },
        );
        let values = [1.0, 2.0];
        let named = [("input", values.as_slice().into())];

        let (planned, plan_binds) = crate::bind_plan::BIND_AND_LOWER_CALLS.scoped(|| {
            super::plan_named(
                Engine::Cpu,
                None,
                &program,
                &[],
                &named,
                &[output],
                proxima_numeric::NumericPolicy::bit_exact().with_flash_narrowing(true),
            )
        });
        let mut plan = planned.expect("a missing routed-expert block does not refuse the plan");

        assert_eq!(plan_binds, 0, "no lowering ran without every block");
        assert!(cpu_plan(&mut plan).bind_memo.is_none());
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn a_configured_cpu_plan_reuses_its_lowered_program_on_the_second_execute() {
        let format = NumericFormat::default()
            .to_dtype()
            .expect("the default format names a dtype");
        let mut program = Vec::new();
        let input = proxima_tensor::spec::input_leaf(
            &mut program,
            format,
            vec![proxima_tensor::Extent::Static(2)],
            "input",
        );
        let output = proxima_tensor::append(
            &mut program,
            proxima_tensor::Op::Elementwise {
                dtype: format,
                body: proxima_tensor::ScalarOp::Negate,
                operands: vec![(
                    input,
                    proxima_tensor::IndexMap::Affine(proxima_tensor::projection(1, &[0])),
                )],
                name: None,
            },
        );
        let values = [1.0, 2.0];
        let named = [("input", values.as_slice().into())];
        let (planned, plan_binds) = crate::bind_plan::BIND_AND_LOWER_CALLS.scoped(|| {
            super::plan_named(
                Engine::Cpu,
                None,
                &program,
                &[],
                &named,
                &[output],
                proxima_numeric::NumericPolicy::bit_exact().with_flash_narrowing(true),
            )
        });
        let mut plan = planned.expect("plans the identity program on the CPU");
        let cpu = cpu_plan(&mut plan);
        assert!(
            cpu.execution_config.is_some(),
            "the configured path binds per execute"
        );
        assert!(
            cpu.bind_memo.is_some(),
            "every block was present at plan time"
        );

        let (first, first_binds) = crate::bind_plan::BIND_AND_LOWER_CALLS
            .scoped(|| super::execute_plan_named(&mut plan, &named));
        first.expect("first execute");
        let (second, second_binds) = crate::bind_plan::BIND_AND_LOWER_CALLS
            .scoped(|| super::execute_plan_named(&mut plan, &named));
        second.expect("second execute");

        assert_eq!(
            plan_binds, 1,
            "the entry's one lowering is the only bind: {plan_binds}"
        );
        assert_eq!(
            first_binds, 0,
            "the first execute takes the lowered program"
        );
        assert_eq!(
            second_binds, 0,
            "the second execute with the same inputs reuses the plan's memo"
        );
    }

    #[cfg(all(feature = "cpu", feature = "instrument"))]
    fn infers_during<R>(work: impl FnOnce() -> R) -> (R, u64) {
        proxima_tensor::instrument::SHAPE_INFER_CALLS.scoped(work)
    }

    #[cfg(all(feature = "cpu", feature = "instrument"))]
    #[test]
    fn a_default_policy_cpu_plan_binds_and_infers_once_at_plan_and_never_at_execute() {
        let (program, output) = rows_program();
        let values = [1.0, 2.0];
        let named = [("input", values.as_slice().into())];

        let ((planned, plan_binds), plan_infers) = infers_during(|| {
            crate::bind_plan::BIND_AND_LOWER_CALLS.scoped(|| {
                super::plan_named(
                    Engine::Cpu,
                    None,
                    &program,
                    &[2],
                    &named,
                    &[output],
                    proxima_numeric::NumericPolicy::default(),
                )
            })
        });
        let mut plan = planned.expect("plans the rows program under the default policy");
        assert!(cpu_plan(&mut plan).execution_config.is_none());
        let ((first, first_binds), first_infers) =
            infers_during(|| execute_rows(&mut plan, &named));
        let ((second, second_binds), second_infers) =
            infers_during(|| execute_rows(&mut plan, &named));

        assert_eq!(
            plan_binds, 1,
            "the entry's one lowering is the plan's only bind"
        );
        assert_eq!(
            plan_infers, 1,
            "the entry's one inference is the plan's only infer"
        );
        assert_eq!(
            (first_binds, first_infers),
            (0, 0),
            "the first execute takes the entry's lowering and shapes"
        );
        assert_eq!(
            (second_binds, second_infers),
            (0, 0),
            "the second execute reuses the retained step"
        );
        assert_eq!(first.root(), second.root());
        assert_eq!(
            cpu_plan(&mut plan).step.binds(),
            0,
            "the step never ran its own binder"
        );
    }

    #[cfg(all(feature = "cpu", feature = "instrument"))]
    #[test]
    fn a_configured_cpu_plan_reads_its_input_contract_from_the_entrys_one_inference() {
        let (program, output) = rows_program();
        let values = [1.0, 2.0];
        let named = [("input", values.as_slice().into())];
        let config = RuntimeConfig {
            engine: String::from("cpu"),
            ..RuntimeConfig::default()
        };

        let (planned, plan_infers) = infers_during(|| {
            super::plan_configured_candidate(
                &config,
                Engine::Cpu,
                None,
                (&program, &[2], &named, &[output]),
                super::Submission::default(),
            )
        });

        planned.expect("plans the rows program under the configured cpu entry");
        assert_eq!(
            plan_infers, 1,
            "the entry's one inference is also the input contract's shapes: {plan_infers}"
        );
    }

    #[cfg(all(feature = "cpu", feature = "instrument"))]
    #[test]
    fn an_exact_activation_cpu_plan_takes_the_entrys_lowering_at_its_first_execute() {
        let (program, output) = rows_program();
        let values = [1.0, 2.0];
        let named = [("input", values.as_slice().into())];

        let ((planned, plan_binds), plan_infers) = infers_during(|| {
            crate::bind_plan::BIND_AND_LOWER_CALLS.scoped(|| {
                super::plan_named_exact(
                    Engine::Cpu,
                    None,
                    &program,
                    &[2],
                    &named,
                    &[output],
                    proxima_numeric::NumericPolicy::default(),
                )
            })
        });
        let mut plan = planned.expect("plans the rows program with exact activations");
        let ((_, first_binds), first_infers) = infers_during(|| execute_rows(&mut plan, &named));

        assert_eq!((plan_binds, plan_infers), (1, 1));
        assert_eq!((first_binds, first_infers), (0, 0));
    }

    #[cfg(all(feature = "cpu", feature = "instrument"))]
    #[test]
    fn a_seeded_cpu_plan_at_new_symbols_binds_and_infers_again() {
        let (program, output) = rows_program();
        let two = [1.0, 2.0];
        let three = [3.0, 4.0, 5.0];
        let named_two = [("input", two.as_slice().into())];
        let named_three = [("input", three.as_slice().into())];
        let mut plan = super::plan_named(
            Engine::Cpu,
            None,
            &program,
            &[2],
            &named_two,
            &[output],
            proxima_numeric::NumericPolicy::default(),
        )
        .expect("plans the rows program under the default policy");
        set_rows(&mut plan, 3);

        let ((moved, binds), infers) = infers_during(|| execute_rows(&mut plan, &named_three));

        let mut fresh = super::plan_named(
            Engine::Cpu,
            None,
            &program,
            &[3],
            &named_three,
            &[output],
            proxima_numeric::NumericPolicy::default(),
        )
        .expect("plans the rows program at three rows");
        let (expected, _) = execute_rows(&mut fresh, &named_three);
        assert!(
            binds >= 1,
            "the seed was lowered at two rows and must not serve three: {binds}"
        );
        assert!(
            infers >= 1,
            "the seed's shapes are two rows' shapes: {infers}"
        );
        assert_eq!(moved.root(), expected.root());
    }

    #[cfg(all(feature = "cpu", feature = "instrument"))]
    #[test]
    fn a_refit_cpu_plan_infers_the_new_symbols_and_matches_a_fresh_plan() {
        let (program, output) = rows_program();
        let two = [1.0, 2.0];
        let three = [3.0, 4.0, 5.0];
        let named_two = [("input", two.as_slice().into())];
        let named_three = [("input", three.as_slice().into())];
        let mut plan = super::plan_named(
            Engine::Cpu,
            None,
            &program,
            &[2],
            &named_two,
            &[output],
            proxima_numeric::NumericPolicy::default(),
        )
        .expect("plans the rows program under the default policy");
        execute_rows(&mut plan, &named_two);
        assert!(super::refit_cpu_symbols(&mut plan, &[3]));

        let ((refit, _binds), infers) = infers_during(|| execute_rows(&mut plan, &named_three));

        let mut fresh = super::plan_named(
            Engine::Cpu,
            None,
            &program,
            &[3],
            &named_three,
            &[output],
            proxima_numeric::NumericPolicy::default(),
        )
        .expect("plans the rows program at three rows");
        let (expected, _) = execute_rows(&mut fresh, &named_three);
        assert_eq!(infers, 1, "the refit infers the new symbols once");
        assert_eq!(refit.root(), expected.root());
    }

    #[cfg(feature = "cpu")]
    fn rows_program() -> (Vec<Op>, NodeId) {
        let format = NumericFormat::default()
            .to_dtype()
            .expect("the default format names a dtype");
        let mut program = Vec::new();
        let input = proxima_tensor::spec::input_leaf(
            &mut program,
            format,
            vec![proxima_tensor::Extent::Symbolic(0)],
            "input",
        );
        let output = proxima_tensor::append(
            &mut program,
            proxima_tensor::Op::Elementwise {
                dtype: format,
                body: proxima_tensor::ScalarOp::Negate,
                operands: vec![(
                    input,
                    proxima_tensor::IndexMap::Affine(proxima_tensor::projection(1, &[0])),
                )],
                name: None,
            },
        );
        (program, output)
    }

    #[cfg(feature = "cpu")]
    fn rows_plan(
        program: &[Op],
        output: NodeId,
        rows: u64,
        named: &[(&str, QuantizedBlock<'_>)],
    ) -> super::Plan {
        super::plan_named(
            Engine::Cpu,
            None,
            program,
            &[rows],
            named,
            &[output],
            proxima_numeric::NumericPolicy::bit_exact().with_flash_narrowing(true),
        )
        .expect("plans the rows program on the CPU")
    }

    #[cfg(feature = "cpu")]
    fn execute_rows(
        plan: &mut super::Plan,
        named: &[(&str, QuantizedBlock<'_>)],
    ) -> (proxima_tensor::Evaluated, u64) {
        let (evaluated, binds) = crate::bind_plan::BIND_AND_LOWER_CALLS
            .scoped(|| super::execute_plan_named(plan, named));
        (evaluated.expect("executes the rows program"), binds)
    }

    #[cfg(feature = "cpu")]
    fn set_rows(plan: &mut super::Plan, rows: u64) {
        let cpu = cpu_plan(plan);
        cpu.symbols = vec![rows];
        cpu.bind_memo = None;
    }

    // a match, not let-else: with only the Cpu variant compiled the fallback arm is cfg'd out instead of irrefutable.
    #[cfg(feature = "cpu")]
    fn cpu_plan(plan: &mut super::Plan) -> &mut super::CpuPlan {
        match plan {
            super::Plan::Cpu(cpu) => cpu,
            #[cfg(any(
                feature = "wgpu-backend",
                feature = "cuda-driver",
                all(feature = "metal", target_os = "macos")
            ))]
            _ => panic!("the CPU engine plans a CPU plan"),
        }
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn a_configured_cpu_plan_binds_again_when_the_symbols_change() {
        let (program, output) = rows_program();
        let two = [1.0, 2.0];
        let three = [3.0, 4.0, 5.0];
        let named_two = [("input", two.as_slice().into())];
        let named_three = [("input", three.as_slice().into())];
        let mut plan = rows_plan(&program, output, 2, &named_two);
        let (_, first_binds) = execute_rows(&mut plan, &named_two);
        set_rows(&mut plan, 3);

        let (rebound, rebinds) = execute_rows(&mut plan, &named_three);

        let mut fresh = rows_plan(&program, output, 3, &named_three);
        let (expected, _) = execute_rows(&mut fresh, &named_three);
        assert_eq!(
            first_binds, 0,
            "the entry's lowering seeded the first execute: {first_binds}"
        );
        assert!(
            rebinds >= 1,
            "different rows must not hit the memo: {rebinds}"
        );
        assert_eq!(rebound.root(), expected.root());
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn a_memoized_cpu_plan_matches_a_fresh_plan_over_a_trace_of_executes() {
        let (program, output) = rows_program();
        let trace = [
            [1.0, 2.0].as_slice(),
            [1.0, 2.0].as_slice(),
            [0.5, -1.5, 7.0].as_slice(),
            [0.5, -1.5, 7.0].as_slice(),
            [1.0, 2.0].as_slice(),
        ];
        let first = [("input", trace[0].into())];
        let mut memoized = rows_plan(&program, output, 2, &first);
        for values in trace {
            let rows = values.len() as u64;
            let named = [("input", values.into())];
            set_rows(&mut memoized, rows);
            let (kept, _) = execute_rows(&mut memoized, &named);

            let mut fresh = rows_plan(&program, output, rows, &named);
            let (expected, _) = execute_rows(&mut fresh, &named);
            assert_eq!(
                kept.root(),
                expected.root(),
                "memoized outputs equal a fresh plan's for {rows} rows"
            );
        }
    }

    #[test]
    fn every_engine_name_round_trips_through_from_str() {
        for engine in [Engine::Cpu, Engine::Gpu] {
            let parsed: Engine = engine
                .name()
                .parse()
                .expect("every engine's own name parses back");
            assert_eq!(parsed, engine);
        }
    }

    #[test]
    fn an_unknown_engine_name_lists_the_known_ones() {
        let error = "quantum"
            .parse::<Engine>()
            .expect_err("quantum names no engine");
        let message = error.to_string();
        assert!(message.contains("quantum"));
        for known in ["cpu", "gpu"] {
            assert!(
                message.contains(known),
                "error should name {known}: {message}"
            );
        }
    }

    // `super::Plan` deliberately carries no `Debug` (its Metal variant wraps
    // device-buffer handles it does not implement `Debug` for either), so
    // `expect_err`/`unwrap_err` cannot be called on `Result<Plan, _>`
    // directly -- this pulls the error out by hand instead.
    // only feature-gated tests below call this, and no single cargo feature
    // combination compiles all three of them at once.
    #[allow(dead_code)]
    fn expect_plan_err(result: Result<super::Plan, BackendError>, message: &str) -> BackendError {
        match result {
            Ok(_) => panic!("{message}"),
            Err(error) => error,
        }
    }

    #[cfg(not(feature = "cpu"))]
    #[test]
    fn requesting_cpu_without_the_feature_errors_naming_it() {
        let error = expect_plan_err(
            super::plan_named(
                Engine::Cpu,
                None,
                &[],
                &[],
                &[],
                &[],
                proxima_numeric::NumericPolicy::default(),
            ),
            "cpu engine must not be selectable when its feature is off",
        );
        assert!(matches!(
            error,
            BackendError::NotCompiled {
                backend: "cpu",
                feature: "cpu"
            }
        ));
    }

    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    #[test]
    fn requesting_metal_without_the_feature_errors_naming_it() {
        let error = expect_plan_err(
            super::plan_named(
                Engine::Gpu,
                Some(super::GpuDriver::Metal),
                &[],
                &[],
                &[],
                &[],
                proxima_numeric::NumericPolicy::default(),
            ),
            "metal driver must not be selectable when its feature is off",
        );
        assert!(matches!(
            error,
            BackendError::NotCompiled {
                backend: "metal",
                feature: "metal"
            }
        ));
    }

    #[test]
    fn from_env_with_a_known_name_resolves_to_its_variant() {
        let engine = super::Engine::from_vars(|_| Some("cpu".to_owned()))
            .expect("cpu is a known engine name");
        assert_eq!(engine, super::Engine::Cpu);
    }

    #[test]
    fn from_env_with_an_unknown_name_errors_without_falling_back() {
        let error = super::Engine::from_vars(|_| Some("quantum".to_owned()))
            .expect_err("quantum names no engine");
        assert!(matches!(
            error,
            BackendError::UnknownName { name } if name == "quantum"
        ));
    }

    #[test]
    fn from_env_unset_falls_back_to_the_compiled_default() {
        let engine = super::Engine::from_vars(|_| None).expect("unset falls back, never errors");
        assert_eq!(engine, super::Engine::default_compiled());
    }

    #[cfg(not(any(
        all(feature = "metal", target_os = "macos"),
        feature = "wgpu-backend",
        feature = "cuda-driver"
    )))]
    #[test]
    fn requesting_gpu_with_no_compiled_driver_never_falls_back_to_cpu() {
        let error = expect_plan_err(
            super::plan_named(
                Engine::Gpu,
                None,
                &[],
                &[],
                &[],
                &[],
                proxima_numeric::NumericPolicy::default(),
            ),
            "gpu with no driver compiled must never silently run on cpu",
        );
        assert!(matches!(error, BackendError::NoGpuDriver));
    }
}

#[cfg(all(test, feature = "cuda-driver"))]
mod hip_routing_tests {
    use proxima_numeric::DType;
    use proxima_tensor::{Extent, IndexMap, NodeId, Op, QuantizedBlock, ScalarOp, projection};

    use super::{BackendError, GpuDriver, plan_named_with_config};
    use crate::backend::hip::error::HipDriverError;
    use crate::config::RuntimeConfig;
    use crate::cuda::HipWave;
    use crate::ffi::hip::HipApi;

    fn negate_program() -> Vec<Op> {
        vec![
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(2)],
                name: Some("input".into()),
            },
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Negate,
                operands: vec![(NodeId(0), IndexMap::Affine(projection(1, &[0])))],
                name: None,
            },
        ]
    }

    #[test]
    fn hip_and_rocm_both_resolve_to_the_hip_driver_with_the_configured_wave() {
        for (name, wave, expected) in [
            ("hip", 0, None),
            ("rocm", 32, Some(HipWave::Wave32)),
            ("hip", 64, Some(HipWave::Wave64)),
        ] {
            let config = RuntimeConfig::builder()
                .with_engine("gpu")
                .with_gpu_driver(name)
                .with_hip_wave(wave)
                .build()
                .expect("hip configs validate");

            let driver =
                super::configured_driver(&config, super::Engine::Gpu).expect("hip resolves");

            assert_eq!(
                driver,
                Some(GpuDriver::Hip {
                    wave: expected,
                    device: 0,
                }),
                "{name} wave {wave}"
            );
        }
    }

    #[test]
    fn hip_device_reaches_the_configured_driver_ordinal() {
        let config = RuntimeConfig::builder()
            .with_engine("gpu")
            .with_gpu_driver("hip")
            .with_hip_device(1)
            .build()
            .expect("device 1 is accepted config data");

        let driver = super::configured_driver(&config, super::Engine::Gpu).expect("hip resolves");

        assert_eq!(
            driver,
            Some(GpuDriver::Hip {
                wave: None,
                device: 1,
            })
        );
    }

    #[test]
    fn planning_on_a_host_without_the_rocm_runtime_is_a_typed_error_naming_the_library() {
        if HipApi::is_available() {
            return;
        }
        let config = RuntimeConfig::builder()
            .with_engine("gpu")
            .with_gpu_driver("hip")
            .build()
            .expect("hip configs validate");
        let input = [1.0_f32, 2.0];
        let named = [("input", QuantizedBlock::Float32(&input))];

        let error =
            match plan_named_with_config(&config, &negate_program(), &[], &named, &[NodeId(1)]) {
                Ok(_) => panic!("no rocm runtime is installed, so planning must not succeed"),
                Err(error) => error,
            };

        match error {
            BackendError::Hip(HipDriverError::RuntimeNotInstalled { tried }) => {
                assert!(tried.contains("amdhip64"), "tried: {tried}");
            }
            other => panic!("expected a typed rocm-unavailable error, got {other:?}"),
        }
    }
}

#[cfg(test)]
mod entry_order_tests {
    const SOURCE: &str = include_str!("backend.rs");

    fn body_of(signature: &str) -> Option<&'static str> {
        let rest = SOURCE.find(signature).map(|start| &SOURCE[start..])?;
        rest.find("\n}\n").map(|end| &rest[..end])
    }

    #[test]
    fn the_entries_hold_no_match_on_the_driver() {
        for signature in [
            "pub fn plan_named(",
            "fn plan_configured_candidate(",
            "pub fn plan_named_with_config(",
            "pub fn plan_named_exact(",
        ] {
            let body = body_of(signature);
            assert_eq!(
                body.map(|text| text.contains("match driver")),
                Some(false),
                "{signature}"
            );
        }
    }

    #[test]
    fn the_entries_hold_no_branch_on_the_engine_above_the_lowering() {
        for signature in [
            "pub fn plan_named(",
            "fn plan_configured_candidate(",
            "pub fn plan_named_with_config(",
            "pub fn plan_named_exact(",
            "fn plan_driver_named(\n    driver: Driver,\n    (program,",
            "fn plan_driver_configured(\n    config: &RuntimeConfig,\n    driver: Driver,\n    program:",
        ] {
            let body = body_of(signature).expect(signature);
            let front = body.find("lower_front(").unwrap_or(body.len());
            let branch = ["match engine", "if engine ==", "engine == Engine"]
                .iter()
                .filter_map(|needle| body.find(needle))
                .min();
            assert!(
                branch.is_none_or(|at| at > front),
                "{signature}: engine branch at {branch:?}, lower_front at {front}"
            );
        }
    }

    #[test]
    fn the_gpu_bodies_lower_before_they_match_the_driver() {
        for signature in [
            "fn plan_driver_named(\n    driver: Driver,\n    (program,",
            "fn plan_driver_configured(\n    config: &RuntimeConfig,\n    driver: Driver,\n    program:",
        ] {
            let body = body_of(signature);
            let lowered = body.and_then(|text| text.find("lower_front("));
            let matched = body.and_then(|text| text.find("match driver"));
            assert!(
                lowered
                    .zip(matched)
                    .is_some_and(|(front, arms)| front < arms),
                "{signature}: lower_front at {lowered:?}, match driver at {matched:?}"
            );
        }
    }
}
