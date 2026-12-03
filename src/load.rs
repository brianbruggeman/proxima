#[cfg(feature = "tokio")]
use std::collections::BTreeMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;

use bytes::Bytes;
use serde_json::Value;

use crate::codec_factory::{
    BytesPassthroughCodecFactory, CodecRegistry, DynCodecFactory, JsonCodecFactory,
};
use crate::config_format::{ConfigFormatRegistry, default_config_format_registry};
use crate::error::ProximaError;
use crate::log_buffer::LogBufferRegistry;
use crate::middlewares::auth::AuthFactory;
use crate::middlewares::client_auth::ClientAuthFactory;
use crate::middlewares::isolate::IsolateFactory;
use crate::middlewares::rate_limit::RateLimitFactory;
use crate::middlewares::retry::RetryFactory;
use proxima_primitives::pipe::SendPipe;

use crate::middlewares::transform::TransformFactory;
use crate::middlewares::validate::ValidateFactory;
use crate::middlewares::write_back::{WriteBack, WriteBackTarget};
use crate::pipe::{PipeHandle, into_handle};
use crate::pipe_factory::PipeFactoryRegistry;
#[cfg(feature = "tokio")]
use crate::pipelines::dag::topological_order;
#[cfg(feature = "tokio")]
use crate::pipelines::executor::{PipelineExecutor, PipelineRunReport};
#[cfg(feature = "tokio")]
use crate::pipelines::spec::{PipelineSpec, StageBody, StageSpec};
#[cfg(feature = "tokio")]
use crate::recording::event::PipelineOutcome;
#[cfg(feature = "recording")]
use crate::recording::factory::RecordingSourceRegistry;
#[cfg(feature = "tokio")]
use crate::recording::{AccumulatingSink, DynRecordingSink, LazyFanOut, deferred_runtime};
#[cfg(feature = "recording")]
use crate::recording::{BinSourceFactory, JsonlSourceFactory};
use crate::request::{Request, Response};
#[cfg(feature = "tokio")]
use crate::scenarios::cel::Program;
#[cfg(feature = "tokio")]
use crate::scenarios::cel::compile_expression;
use crate::schema::SchemaRegistry;
#[cfg(feature = "http1")]
use crate::shared_http::SharedHttpClient;
use crate::telemetry::{Metrics, NoopTelemetry, TelemetryHandle};

/// The shared hyper client pool, when the `http1` feature (hyper-backed)
/// is built; a zero-sized placeholder otherwise. `LoadContext::http_client`
/// carries this so the struct shape doesn't fork on the feature — nothing
/// downstream reads it unless `http1` is also on (see
/// `default_pipe_factory_registry`'s hyper-gated registration arms).
#[cfg(feature = "http1")]
pub type HttpClientHandle = SharedHttpClient;
#[cfg(not(feature = "http1"))]
pub type HttpClientHandle = ();
use crate::upstreams::callback::CallbackPipeFactory;
use crate::upstreams::fs::FsPipeFactory;
// HttpPipeFactory (hyper backend) is referenced only by the `http-hyper`
// use-sites in default_pipe_factory_registry; gate the import to match, so a
// prime-runtime build without an http backend does not see it as unused.
#[cfg(feature = "http-hyper")]
use crate::upstreams::http::HttpPipeFactory;
use crate::upstreams::kv_cache::{KvCacheFactory, build_kv_cache};
use crate::upstreams::kv_file::{KvFileFactory, build_kv_file};
use crate::upstreams::kv_upstream::KvUpstream;
#[cfg(feature = "tokio")]
use crate::upstreams::process::ProcessPipeFactory;
#[cfg(unix)]
use crate::upstreams::process_rpc::ProcessRpcPipeFactory;
#[cfg(feature = "recording")]
use crate::upstreams::record::RecordPipeFactory;
#[cfg(feature = "recording")]
use crate::upstreams::replay::ReplayPipeFactory;
#[cfg(any(feature = "tcp", feature = "unix"))]
use crate::upstreams::stream_passthrough::StreamPassthroughPipeFactory;
use crate::upstreams::synth::SynthPipeFactory;
#[cfg(feature = "vm")]
use crate::upstreams::vm::VmPipeFactory;
use proxima_patterns::kv::KvHandle;

/// Registers an existing factory under a second name. Used to expose the hyper
/// `"http"` backend as the selectable `"http-tokio"` wire alongside the prime
/// default, so a `"wire":"tokio"` upstream resolves to hyper in a both-wires build.
#[cfg(all(
    feature = "http-hyper",
    any(unix, windows),
    feature = "http-prime-deps",
    feature = "runtime-prime"
))]
struct AliasFactory {
    alias: &'static str,
    inner: Arc<dyn crate::pipe_factory::PipeFactory>,
}

#[cfg(all(
    feature = "http-hyper",
    any(unix, windows),
    feature = "http-prime-deps",
    feature = "runtime-prime"
))]
impl crate::pipe_factory::PipeFactory for AliasFactory {
    fn name(&self) -> &str {
        self.alias
    }

    fn build(
        &self,
        spec: &Value,
        inner: Option<PipeHandle>,
    ) -> Pin<Box<dyn Future<Output = Result<PipeHandle, ProximaError>> + Send + '_>> {
        self.inner.build(spec, inner)
    }
}
use proxima_patterns::balancer::selection::{
    Fallthrough, LeastConn, MissPolicy, RoundRobin, SelectionHandle, WeightedLeastConn,
    WeightedRoundRobin,
};
use proxima_patterns::balancer::upstream_ref::UpstreamRef;

#[derive(Clone)]
pub struct LoadContext {
    pub registry: Arc<PipeFactoryRegistry>,
    /// Producer (source) factories keyed by `type`, the `SourceFactory`
    /// analogue of `registry`. Empty by default — an embedding application
    /// registers `IntervalSourceFactory`/`ScheduledTriggerSourceFactory`/its
    /// own `SourceFactory` impls the same way it would register a
    /// `PipeFactory`.
    pub source_registry: Arc<proxima_primitives::pipe::SourceFactoryRegistry>,
    /// Shared spigot armed at serve; the `record` upstream's durable sink
    /// stays inert until then (C7 spigot model).
    #[cfg(feature = "recording")]
    pub recording_spigot: crate::recording::DeferredRuntime,
    #[cfg(feature = "recording")]
    pub recording_source_registry: Arc<RecordingSourceRegistry>,
    pub codec_registry: Arc<CodecRegistry>,
    pub config_formats: Arc<ConfigFormatRegistry>,
    pub schemas: Arc<SchemaRegistry>,
    pub log_buffers: Arc<LogBufferRegistry>,
    pub telemetry: TelemetryHandle,
    pub metrics: Option<Arc<Metrics>>,
    pub http_client: HttpClientHandle,
    /// Absolute directory of the config file being loaded, e.g.
    /// `/srv/lambda`; relative file paths in a pipe spec resolve against it.
    pub config_dir: Option<PathBuf>,
}

#[cfg(feature = "http1")]
pub(crate) fn new_http_client_handle() -> HttpClientHandle {
    SharedHttpClient::new()
}
#[cfg(not(feature = "http1"))]
pub(crate) fn new_http_client_handle() -> HttpClientHandle {}

impl LoadContext {
    pub fn with_default_registry() -> Result<Self, ProximaError> {
        // `HttpClientHandle` is `()` under the default (no `http1`) build —
        // clippy only sees one arm per build, so this looks like a
        // pointless unit binding there; it's `SharedHttpClient` under `http1`.
        #[allow(clippy::let_unit_value)]
        let http_client = new_http_client_handle();
        let log_buffers = Arc::new(LogBufferRegistry::new());
        #[cfg(feature = "recording")]
        let recording_spigot = crate::recording::deferred_runtime();
        #[cfg(feature = "recording")]
        let recording_source_registry = Arc::new(default_recording_source_registry()?);
        let codec_registry = Arc::new(default_codec_registry()?);
        let config_formats = Arc::new(default_config_format_registry()?);
        let schemas = Arc::new(SchemaRegistry::new());
        crate::schema::register_scenario_schemas(&schemas)?;
        let registry = Arc::new(default_pipe_factory_registry(
            &http_client,
            #[cfg(feature = "recording")]
            recording_source_registry.clone(),
            log_buffers.clone(),
            schemas.clone(),
        )?);
        // record upstream needs a Weak<PipeFactoryRegistry> to recursively
        // resolve its `inner` spec; register after the Arc is constructed.
        #[cfg(feature = "recording")]
        registry.register(Arc::new(RecordPipeFactory::new(
            Arc::downgrade(&registry),
            recording_spigot.clone(),
        )))?;
        // client-auth's oauth scheme resolves its token-endpoint sub-pipe
        // through this same registry, so register it with a weak handle.
        registry.register(Arc::new(ClientAuthFactory::new(Arc::downgrade(&registry))))?;
        let metrics = Arc::new(Metrics::default());
        Ok(Self {
            registry,
            source_registry: Arc::new(proxima_primitives::pipe::SourceFactoryRegistry::new()),
            #[cfg(feature = "recording")]
            recording_spigot,
            #[cfg(feature = "recording")]
            recording_source_registry,
            codec_registry,
            config_formats,
            schemas,
            log_buffers,
            telemetry: metrics.clone(),
            metrics: Some(metrics),
            http_client,
            config_dir: None,
        })
    }

    pub fn with_noop_telemetry() -> Result<Self, ProximaError> {
        // `HttpClientHandle` is `()` under the default (no `http1`) build —
        // clippy only sees one arm per build, so this looks like a
        // pointless unit binding there; it's `SharedHttpClient` under `http1`.
        #[allow(clippy::let_unit_value)]
        let http_client = new_http_client_handle();
        let log_buffers = Arc::new(LogBufferRegistry::new());
        #[cfg(feature = "recording")]
        let recording_spigot = crate::recording::deferred_runtime();
        #[cfg(feature = "recording")]
        let recording_source_registry = Arc::new(default_recording_source_registry()?);
        let codec_registry = Arc::new(default_codec_registry()?);
        let config_formats = Arc::new(default_config_format_registry()?);
        let schemas = Arc::new(SchemaRegistry::new());
        crate::schema::register_scenario_schemas(&schemas)?;
        let registry = Arc::new(default_pipe_factory_registry(
            &http_client,
            #[cfg(feature = "recording")]
            recording_source_registry.clone(),
            log_buffers.clone(),
            schemas.clone(),
        )?);
        #[cfg(feature = "recording")]
        registry.register(Arc::new(RecordPipeFactory::new(
            Arc::downgrade(&registry),
            recording_spigot.clone(),
        )))?;
        // client-auth's oauth scheme resolves its token-endpoint sub-pipe
        // through this same registry, so register it with a weak handle.
        registry.register(Arc::new(ClientAuthFactory::new(Arc::downgrade(&registry))))?;
        Ok(Self {
            registry,
            source_registry: Arc::new(proxima_primitives::pipe::SourceFactoryRegistry::new()),
            #[cfg(feature = "recording")]
            recording_spigot,
            #[cfg(feature = "recording")]
            recording_source_registry,
            codec_registry,
            config_formats,
            schemas,
            log_buffers,
            telemetry: Arc::new(NoopTelemetry),
            metrics: None,
            http_client,
            config_dir: None,
        })
    }

    /// A copy of this context whose relative file paths in pipe specs resolve
    /// against `config_dir`; `None` keeps the directory already set.
    #[must_use]
    pub fn with_config_dir(&self, config_dir: Option<PathBuf>) -> Self {
        let mut anchored = self.clone();
        if config_dir.is_some() {
            anchored.config_dir = config_dir;
        }
        anchored
    }

    fn anchor_spec(&self, spec: &Value, factory: &dyn crate::pipe_factory::PipeFactory) -> Value {
        let mut anchored = self.anchor_paths(spec, factory.path_fields());
        for field in factory.nested_fields() {
            if let Some(nested) = spec.get(*field) {
                anchored[*field] = self.anchor_nested(nested);
            }
        }
        anchored
    }

    fn anchor_nested(&self, spec: &Value) -> Value {
        spec.get("type")
            .and_then(Value::as_str)
            .and_then(|type_field| self.registry.get(type_field).ok())
            .map_or_else(
                || spec.clone(),
                |factory| self.anchor_spec(spec, factory.as_ref()),
            )
    }

    fn anchor_paths(&self, spec: &Value, fields: &[&str]) -> Value {
        let mut anchored = spec.clone();
        let Some(config_dir) = &self.config_dir else {
            return anchored;
        };
        for field in fields {
            let Some(text) = spec.get(*field).and_then(Value::as_str) else {
                continue;
            };
            if Path::new(text).is_relative() {
                let joined = config_dir.join(text).to_string_lossy().into_owned();
                anchored[*field] = Value::String(joined);
            }
        }
        anchored
    }

    #[cfg(feature = "recording")]
    pub fn register_recording_source(
        &self,
        factory: crate::recording::factory::DynRecordingSourceFactory,
    ) -> Result<(), ProximaError> {
        self.recording_source_registry.register(factory)
    }

    pub fn register_codec(&self, factory: DynCodecFactory) -> Result<(), ProximaError> {
        self.codec_registry.register(factory)
    }
}

fn default_pipe_factory_registry(
    http_client: &HttpClientHandle,
    #[cfg(feature = "recording")] sources: Arc<RecordingSourceRegistry>,
    log_buffers: Arc<LogBufferRegistry>,
    schemas: Arc<SchemaRegistry>,
) -> Result<PipeFactoryRegistry, ProximaError> {
    let registry = PipeFactoryRegistry::new();
    // http_client feeds only the cfg-gated http backends below; mark it used so
    // a build with neither the prime nor the hyper http backend (e.g. a prime
    // runtime without http-prime-deps) does not see the param as unused.
    let _ = &http_client;
    // log_buffers only feeds the tokio-gated process upstream below; mark it
    // used so a tokio-free default build doesn't see the param as unused.
    let _ = &log_buffers;
    registry.register(Arc::new(KvCacheFactory))?;
    registry.register(Arc::new(KvFileFactory))?;
    // `http` upstream backend: PRIME is the default whenever the prime
    // runtime is active on a supported OS — the prime `TcpStream` registers with the
    // per-worker reactor (`CURRENT_REACTOR`), so it can only be driven on a
    // prime CoreShard worker, not a plain tokio runtime. Hyper is the
    // backend otherwise: on the tokio runtime or an explicit `http-hyper` wire.
    // The `Client` requests-style API resolves its pipe through this
    // registry, so the backend swaps without touching the client surface.
    // prime is the default `"http"` backend whenever it is available.
    #[cfg(all(
        any(unix, windows),
        feature = "http-prime-deps",
        feature = "runtime-prime"
    ))]
    registry.register(Arc::new(proxima_http::http1::PrimeHttpPipeFactory::new()))?;
    // hyper backs `"http"` directly only when prime is unavailable.
    #[cfg(all(
        feature = "http-hyper",
        not(all(
            any(unix, windows),
            feature = "http-prime-deps",
            feature = "runtime-prime"
        ))
    ))]
    registry.register(Arc::new(HttpPipeFactory::with_shared_client(
        http_client.clone(),
    )))?;
    // when BOTH wires are built, hyper is the selectable tokio-compat wire under
    // `"http-tokio"`, chosen per-upstream via `"wire":"tokio"` — default stays prime.
    #[cfg(all(
        feature = "http-hyper",
        any(unix, windows),
        feature = "http-prime-deps",
        feature = "runtime-prime"
    ))]
    registry.register(Arc::new(AliasFactory {
        alias: "http-tokio",
        inner: Arc::new(HttpPipeFactory::with_shared_client(http_client.clone())),
    }))?;
    registry.register(Arc::new(SynthPipeFactory))?;
    // `grpc` upstream backend: gRPC-over-HTTP/2 via the native h2 client over the
    // prime transport. Same prime-only availability as the prime `http` backend.
    #[cfg(all(
        feature = "http-prime",
        feature = "http2",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    registry.register(Arc::new(crate::upstreams::grpc_h2::GrpcH2PipeFactory::new()))?;
    // `pgwire` protocol terminal: reached via `{"type":"pgwire", ...}` or the
    // `.pgwire(dsn)` builder sugar — the PostgreSQL client over prime TCP.
    #[cfg(all(
        feature = "pgwire-client",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    registry.register(Arc::new(crate::upstreams::pgwire::PgwirePipeFactory::new()))?;
    // `redis` protocol terminal: reached via `{"type":"redis", ...}` or the
    // `.redis(dsn)` / `.valkey(dsn)` builder sugar — the Redis/Valkey client
    // over prime TCP.
    #[cfg(all(
        feature = "redis-client",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    registry.register(Arc::new(crate::upstreams::redis::RedisPipeFactory::new()))?;
    // `h3-native` protocol terminal: reached via `{"type":"h3-native", ...}`
    // or the `.h3_native(url)` builder sugar — HTTP/3 over the native sans-IO
    // QUIC + H3 stack (prime UDP), the dual-surface peer of the quinn
    // `Http3Upstream` (P7).
    #[cfg(all(
        feature = "h3-native-upstream",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    registry.register(Arc::new(
        crate::upstreams::h3_native::H3NativeUpstreamFactory::new(),
    ))?;
    registry.register(Arc::new(FsPipeFactory))?;
    #[cfg(feature = "recording")]
    registry.register(Arc::new(ReplayPipeFactory::new(sources)))?;
    registry.register(Arc::new(CallbackPipeFactory))?;
    #[cfg(any(feature = "tcp", feature = "unix"))]
    registry.register(Arc::new(StreamPassthroughPipeFactory::new()))?;
    #[cfg(feature = "tokio")]
    registry.register(Arc::new(ProcessPipeFactory::with_log_buffer_registry(
        log_buffers,
    )))?;
    #[cfg(unix)]
    registry.register(Arc::new(ProcessRpcPipeFactory))?;
    #[cfg(feature = "vm")]
    registry.register(Arc::new(VmPipeFactory))?;
    registry.register(Arc::new(RetryFactory))?;
    registry.register(Arc::new(RateLimitFactory))?;
    registry.register(Arc::new(TransformFactory))?;
    registry.register(Arc::new(AuthFactory))?;
    // client-auth is registered in the context constructors below — its oauth
    // scheme needs the registry Arc to resolve the token-endpoint sub-pipe.
    registry.register(Arc::new(IsolateFactory))?;
    registry.register(Arc::new(ValidateFactory::new(schemas)))?;
    Ok(registry)
}

#[cfg(feature = "recording")]
fn default_recording_source_registry() -> Result<RecordingSourceRegistry, ProximaError> {
    let registry = RecordingSourceRegistry::new();
    registry.register(Arc::new(JsonlSourceFactory))?;
    registry.register(Arc::new(BinSourceFactory))?;
    Ok(registry)
}

fn default_codec_registry() -> Result<CodecRegistry, ProximaError> {
    let registry = CodecRegistry::new();
    registry.register(Arc::new(JsonCodecFactory))?;
    registry.register(Arc::new(BytesPassthroughCodecFactory))?;
    Ok(registry)
}

impl std::fmt::Debug for LoadContext {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LoadContext")
            .field("registered", &self.registry.names())
            .field("metrics", &self.metrics.is_some())
            .finish()
    }
}

pub async fn load(
    spec: impl Into<Spec>,
    context: &LoadContext,
) -> Result<PipeHandle, ProximaError> {
    let spec = spec.into();
    let context = context.with_config_dir(spec.config_dir()?);
    let resolved = spec.resolve(&context.config_formats)?;
    let (handle, _) = build_pipe(&resolved, &context).await?;
    Ok(handle)
}

pub enum Spec {
    Path(std::path::PathBuf),
    Inline(Value),
    /// Inline source text. `format` of `None` triggers sniff (try-parse in
    /// registration order); `Some("toml" | "json" | "yaml" | ...)` hints
    /// the format directly. Use this instead of `Spec::Toml` for new code.
    Raw {
        content: String,
        format: Option<String>,
    },
    /// Equivalent to `Spec::Raw { content, format: Some("toml") }`. Kept
    /// for backwards compatibility.
    Toml(String),
    Handle(PipeHandle),
}

impl Spec {
    /// The absolute directory holding the config file, for a path spec.
    pub fn config_dir(&self) -> Result<Option<PathBuf>, ProximaError> {
        let Self::Path(path) = self else {
            return Ok(None);
        };
        let absolute = std::path::absolute(path).map_err(ProximaError::Io)?;
        Ok(absolute.parent().map(Path::to_path_buf))
    }

    pub fn resolve(self, formats: &ConfigFormatRegistry) -> Result<ResolvedSpec, ProximaError> {
        match self {
            Self::Path(path) => Ok(ResolvedSpec::Value(load_value_from_path(&path, formats)?)),
            Self::Inline(value) => Ok(ResolvedSpec::Value(value)),
            Self::Raw { content, format } => Ok(ResolvedSpec::Value(
                formats.parse_with_hint(&content, format.as_deref())?,
            )),
            Self::Toml(text) => Ok(ResolvedSpec::Value(
                formats.parse_with_hint(&text, Some("toml"))?,
            )),
            Self::Handle(handle) => Ok(ResolvedSpec::Handle(handle)),
        }
    }
}

pub enum ResolvedSpec {
    Value(Value),
    Handle(PipeHandle),
}

impl ResolvedSpec {
    pub fn as_value_mut(&mut self) -> Option<&mut Value> {
        match self {
            Self::Value(value) => Some(value),
            Self::Handle(_) => None,
        }
    }
}

impl From<&str> for Spec {
    fn from(path: &str) -> Self {
        Self::Path(std::path::PathBuf::from(path))
    }
}

impl From<String> for Spec {
    fn from(path: String) -> Self {
        Self::Path(std::path::PathBuf::from(path))
    }
}

impl From<&Path> for Spec {
    fn from(path: &Path) -> Self {
        Self::Path(path.to_path_buf())
    }
}

impl From<std::path::PathBuf> for Spec {
    fn from(path: std::path::PathBuf) -> Self {
        Self::Path(path)
    }
}

impl From<Value> for Spec {
    fn from(value: Value) -> Self {
        Self::Inline(value)
    }
}

fn load_value_from_path(
    path: &Path,
    formats: &ConfigFormatRegistry,
) -> Result<Value, ProximaError> {
    let text = std::fs::read_to_string(path).map_err(ProximaError::Io)?;
    let extension = path.extension().and_then(|ext| ext.to_str());
    match extension {
        Some(ext) => match formats.get_by_extension(ext) {
            Ok(factory) => factory.parse(&text),
            // unknown extension — fall through to sniff so callers can
            // ship `.config`, `.cfg`, or no extension and still load.
            Err(_) => formats.parse_sniff(&text),
        },
        None => formats.parse_sniff(&text),
    }
}

#[derive(Clone)]
struct BuiltUpstream {
    handle: PipeHandle,
    kv_backend: Option<Arc<dyn KvHandle>>,
    label: String,
}

type BuildResult = Result<(PipeHandle, Option<Arc<dyn KvHandle>>), ProximaError>;

fn build_pipe<'context>(
    spec: &'context ResolvedSpec,
    context: &'context LoadContext,
) -> Pin<Box<dyn Future<Output = BuildResult> + Send + 'context>> {
    Box::pin(async move {
        let value = match spec {
            ResolvedSpec::Handle(handle) => return Ok((handle.clone(), None)),
            ResolvedSpec::Value(value) => value,
        };

        // gather the inner handle + optional kv backend per spec shape,
        // then apply the middleware stack uniformly. without this single
        // exit point, single-upstream specs like `{"http": ..., "retry":
        // ...}` would silently bypass the middleware; only the
        // `upstreams` array path used to attach middleware via
        // `build_composed`. that was a real bug — porcelain callers
        // assumed retry attached on http shorthand and didn't.
        let (handle, kv_backend): (PipeHandle, Option<Arc<dyn KvHandle>>) =
            if let Some(http) = value.get("http") {
                // `.quic()` (`ClientTransportExt`) dispatches through the
                // NATIVE h3 upstream instead of the ordinary h1/h2 prime
                // client — the bug fix: `transport` used to never reach
                // this branch at all (only `canonical_http`'s forwarded
                // fields did, and `transport` wasn't among them), so
                // `.http(url).quic()` silently dialed the plaintext/ALPN
                // h1 client every time. See `canonical_h3`'s own doc for
                // the field-forwarding contract.
                if value.get("transport").and_then(Value::as_str) == Some("quic") {
                    let canonical = canonical_h3(http, value)?;
                    let factory = context.registry.get("h3-native")?;
                    (factory.build(&canonical, None).await?, None)
                } else {
                    let canonical = canonical_http(http, value)?;
                    // default prime; `"wire":"tokio"` selects the tokio-compat (hyper)
                    // wire when both are built — compatibility for tokio-only upstreams.
                    // falls back to `"http"` when the tokio wire isn't registered.
                    let key = match value.get("wire").and_then(Value::as_str) {
                        Some("tokio") if context.registry.get("http-tokio").is_ok() => "http-tokio",
                        _ => "http",
                    };
                    let factory = context.registry.get(key)?;
                    (factory.build(&canonical, None).await?, None)
                }
            } else if let Some(grpc) = value.get("grpc") {
                // gRPC transport: same `{url} + name/timeout/headers` canonical
                // shape as http; the `grpc` factory stacks the h2 client.
                let canonical = canonical_http(grpc, value)?;
                let factory = context.registry.get("grpc")?;
                (factory.build(&canonical, None).await?, None)
            } else if let Some(synth) = value.get("synth") {
                let factory = context.registry.get("synth")?;
                (factory.build(synth, None).await?, None)
            } else if let Some(replay) = value.get("replay") {
                let factory = context.registry.get("replay")?;
                (factory.build(replay, None).await?, None)
            } else if let Some(callback) = value.get("callback") {
                let factory = context.registry.get("callback")?;
                (factory.build(callback, None).await?, None)
            } else if let Some(process) = value.get("process") {
                let factory = context.registry.get("process")?;
                let canonical = canonical_process(process, value)?;
                (factory.build(&canonical, None).await?, None)
            } else if let Some(rpc) = value.get("process_rpc") {
                let factory = context.registry.get("process_rpc")?;
                let canonical = canonical_process(rpc, value)?;
                (factory.build(&canonical, None).await?, None)
            } else if let Some(fs) = value.get("fs") {
                let factory = context.registry.get("fs")?;
                (factory.build(fs, None).await?, None)
            } else if let Some(kv) = value.get("kv") {
                let backend_name = kv.as_str().ok_or_else(|| {
                    ProximaError::Config("`kv` shorthand must be a string backend".into())
                })?;
                let factory_key = format!("kv:{backend_name}");
                let list_mode = value
                    .get("list_mode")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if backend_name == "cache" {
                    let canonical = canonical_kv(kv, value)?;
                    let backend = build_kv_cache(&canonical)?;
                    let upstream = KvUpstream::new(backend.clone()).with_list_mode(list_mode);
                    let handle: PipeHandle = into_handle(upstream);
                    let kv_handle: Arc<dyn KvHandle> = backend;
                    (handle, Some(kv_handle))
                } else if backend_name == "file" {
                    let canonical = canonical_kv(kv, value)?;
                    let backend = build_kv_file(&canonical)?;
                    let upstream = KvUpstream::new(backend.clone()).with_list_mode(list_mode);
                    let handle: PipeHandle = into_handle(upstream);
                    let kv_handle: Arc<dyn KvHandle> = backend;
                    (handle, Some(kv_handle))
                } else {
                    let factory = context.registry.get(&factory_key)?;
                    let canonical = canonical_kv(kv, value)?;
                    (factory.build(&canonical, None).await?, None)
                }
            } else if value.get("upstreams").is_some() {
                // build_composed handles its own middleware-apply + write-back.
                // skip the post-process step below to avoid double-wrapping.
                let handle = build_composed(value, context).await?;
                return Ok((handle, None));
            } else if value.get("pipeline").is_some() {
                (build_pipeline(value, context).await?, None)
            } else if let Some(type_field) = value.get("type").and_then(Value::as_str) {
                let factory = context.registry.get(type_field)?;
                let anchored = context.anchor_spec(value, factory.as_ref());
                (factory.build(&anchored, None).await?, None)
            } else {
                return Err(ProximaError::Config(
                    "spec must include `upstreams`, `http`, `kv`, or a `type` discriminator".into(),
                ));
            };

        let wrapped = apply_middleware_stack(handle, value, context).await?;
        Ok((wrapped, kv_backend))
    })
}

fn canonical_http(http_field: &Value, full: &Value) -> Result<Value, ProximaError> {
    let url = http_field
        .as_str()
        .ok_or_else(|| ProximaError::Config("`http` shorthand must be a string url".into()))?;
    let mut spec = serde_json::Map::new();
    spec.insert("url".into(), Value::String(url.into()));
    for forwarded in [
        "name",
        "timeout",
        "method",
        "headers",
        "proxy",
        "response",
        "transport",
        "tls_client",
    ] {
        if let Some(value) = full.get(forwarded) {
            spec.insert(forwarded.into(), value.clone());
        }
    }
    Ok(Value::Object(spec))
}

/// Canonicalize a `{"http": url, "transport": "quic", ...}` spec for the
/// `h3-native` factory ([`crate::upstreams::h3_native::H3NativeUpstreamFactory`])
/// — the `.quic()` sibling of [`canonical_http`]. Forwards exactly the
/// fields `H3NativeConfig` reads (`addr`/`server_name`/`insecure`/
/// `timeout_ms`; see `src/upstreams/h3_native.rs`), plus the `http` shorthand
/// itself as `url` (mirroring `canonical_http`'s `url` field) so a bare
/// `.http(url).quic()` needs no other axis to dial — `H3NativeConfig::into_dial`
/// still requires the url's host to be an IP literal until hostname
/// resolution lands (see its own doc).
fn canonical_h3(http_field: &Value, full: &Value) -> Result<Value, ProximaError> {
    let url = http_field
        .as_str()
        .ok_or_else(|| ProximaError::Config("`http` shorthand must be a string url".into()))?;
    let mut spec = serde_json::Map::new();
    spec.insert("url".into(), Value::String(url.into()));
    for forwarded in ["addr", "server_name", "insecure", "timeout_ms"] {
        if let Some(value) = full.get(forwarded) {
            spec.insert(forwarded.into(), value.clone());
        }
    }
    Ok(Value::Object(spec))
}

fn canonical_process(process_field: &Value, full: &Value) -> Result<Value, ProximaError> {
    let mut spec = if let Some(table) = process_field.as_object() {
        table.clone()
    } else {
        return Err(ProximaError::Config(
            "`process` block must be a table (e.g. [pipe.process])".into(),
        ));
    };
    if let Some(name) = full.get("name").and_then(Value::as_str) {
        spec.entry("name".to_string())
            .or_insert_with(|| Value::String(name.to_string()));
    }
    Ok(Value::Object(spec))
}

fn canonical_kv(_kv_field: &Value, full: &Value) -> Result<Value, ProximaError> {
    let mut spec = serde_json::Map::new();
    for forwarded in [
        "ttl",
        "max_entries",
        "max_bytes",
        "name",
        "eviction",
        "url",
        "version",
        "path",
    ] {
        if let Some(value) = full.get(forwarded) {
            spec.insert(forwarded.into(), value.clone());
        }
    }
    Ok(Value::Object(spec))
}

async fn build_composed(spec: &Value, context: &LoadContext) -> Result<PipeHandle, ProximaError> {
    let upstream_specs = spec
        .get("upstreams")
        .and_then(Value::as_array)
        .ok_or_else(|| ProximaError::Config("`upstreams` must be an array".into()))?;
    let mut built: Vec<BuiltUpstream> = Vec::with_capacity(upstream_specs.len());
    for entry in upstream_specs {
        let label = entry
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("upstream-{}", built.len()));
        let (handle, kv_backend) = build_pipe(&ResolvedSpec::Value(entry.clone()), context).await?;
        built.push(BuiltUpstream {
            handle,
            kv_backend,
            label,
        });
    }

    let outer_label = spec
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("composed")
        .to_string();

    let upstream_refs: Vec<UpstreamRef> = built
        .iter()
        .zip(upstream_specs.iter())
        .map(|(item, spec_entry)| {
            let weight = spec_entry
                .get("weight")
                .and_then(Value::as_u64)
                .unwrap_or(1) as u32;
            UpstreamRef::new(item.handle.clone(), item.label.clone(), weight)
        })
        .collect();
    let selection = build_selection(spec.get("select"))?;
    let dispatch = DispatchPipe::new(upstream_refs, selection, &outer_label);

    let write_back_targets = parse_write_back_targets(spec, &built)?;
    let mut handle: PipeHandle = if write_back_targets.is_empty() {
        into_handle(dispatch)
    } else {
        let write_back = WriteBack::new(into_handle(dispatch), write_back_targets);
        into_handle(write_back)
    };

    handle = apply_middleware_stack(handle, spec, context).await?;

    // `outer_label` was previously re-attached via a `Labeled` wrapper so
    // callers could recover it through `Pipe::name()`; that method (and the
    // wrapper's sole purpose) is gone — the pipe registry key IS the name
    // now (TARGET 3), so `outer_label`'s only remaining job is the
    // `DispatchPipe` label above.
    Ok(handle)
}

#[cfg(not(feature = "tokio"))]
async fn build_pipeline(spec: &Value, _context: &LoadContext) -> Result<PipeHandle, ProximaError> {
    let name = spec
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("pipeline");
    Err(ProximaError::Config(format!(
        "`pipeline` requires the `tokio` feature (pipe `{name}`)"
    )))
}

/// Builds a `pipeline` spec: `pipes` go through [`build_pipe`] like
/// `upstreams` do in [`build_composed`], `stages` parse as a
/// [`PipelineSpec`] and are validated here so a bad pipeline never serves.
/// The handle runs the pipeline per request; see `PipelinePipe`.
#[cfg(feature = "tokio")]
async fn build_pipeline(spec: &Value, context: &LoadContext) -> Result<PipeHandle, ProximaError> {
    let pipeline = spec.get("pipeline").unwrap_or(&Value::Null);
    let pipes = build_pipeline_pipes(pipeline, context).await?;
    let pipeline_spec = parse_pipeline_spec(spec, pipeline)?;
    let output = parse_pipeline_output(pipeline.get("output"))?;
    check_pipeline(&pipeline_spec, &pipes, &output)?;
    let guards = compile_guards(&pipeline_spec)?;
    Ok(into_handle(PipelinePipe {
        sink: pipeline_sink(),
        pipes,
        spec: pipeline_spec,
        guards,
        output,
    }))
}

/// The pipeline `output`: one stage's value, or the first of a list that ran.
#[cfg(feature = "tokio")]
#[derive(Debug, Clone, PartialEq, Eq)]
enum PipelineOutput {
    Stage(String),
    FirstOf(Vec<String>),
}

#[cfg(feature = "tokio")]
fn parse_pipeline_output(output: Option<&Value>) -> Result<PipelineOutput, ProximaError> {
    match output {
        Some(Value::String(name)) => Ok(PipelineOutput::Stage(name.clone())),
        Some(Value::Array(names)) => names
            .iter()
            .map(|name| name.as_str().map(str::to_string))
            .collect::<Option<Vec<String>>>()
            .map(PipelineOutput::FirstOf)
            .ok_or_else(|| {
                ProximaError::Config("`pipeline.output` list must hold stage names".into())
            }),
        _ => Err(ProximaError::Config(
            "`pipeline.output` must name a stage or list stages".into(),
        )),
    }
}

/// Compiles every stage `when` once, at load; the pipe reuses the programs
/// on each call through `PipelineExecutor::with_guards`.
#[cfg(feature = "tokio")]
fn compile_guards(spec: &PipelineSpec) -> Result<BTreeMap<String, Arc<Program>>, ProximaError> {
    let mut guards = BTreeMap::new();
    for stage in &spec.stages {
        let Some(when) = &stage.when else { continue };
        let program = compile_expression(when)
            .map_err(|err| ProximaError::Config(format!("stage `{}` when: {err}", stage.name)))?;
        guards.insert(stage.name.clone(), Arc::new(program));
    }
    Ok(guards)
}

#[cfg(feature = "tokio")]
fn parse_pipeline_spec(spec: &Value, pipeline: &Value) -> Result<PipelineSpec, ProximaError> {
    let stages = pipeline.get("stages").cloned().unwrap_or(Value::Null);
    let stages: Vec<StageSpec> = serde_json::from_value(stages)
        .map_err(|err| ProximaError::Config(format!("pipeline `stages`: {err}")))?;
    let name = spec.get("name").and_then(Value::as_str).map(str::to_string);
    Ok(PipelineSpec { name, stages })
}

#[cfg(feature = "tokio")]
fn pipeline_sink() -> DynRecordingSink {
    Arc::new(AccumulatingSink::with_defaults(Arc::new(LazyFanOut::new(
        Vec::new(),
        deferred_runtime(),
    ))))
}

#[cfg(feature = "tokio")]
async fn build_pipeline_pipes(
    pipeline: &Value,
    context: &LoadContext,
) -> Result<BTreeMap<String, PipeHandle>, ProximaError> {
    let pipe_specs = pipeline
        .get("pipes")
        .and_then(Value::as_object)
        .ok_or_else(|| ProximaError::Config("`pipeline.pipes` must be a map".into()))?;
    let mut pipes = BTreeMap::new();
    for (name, entry) in pipe_specs {
        let (handle, _) = build_pipe(&ResolvedSpec::Value(entry.clone()), context).await?;
        pipes.insert(name.clone(), handle);
    }
    Ok(pipes)
}

#[cfg(feature = "tokio")]
fn check_pipeline(
    spec: &PipelineSpec,
    pipes: &BTreeMap<String, PipeHandle>,
    output: &PipelineOutput,
) -> Result<(), ProximaError> {
    spec.validate()?;
    topological_order(spec)?;
    check_stage_pipes(spec, pipes)?;
    check_output_stage(spec, output)
}

#[cfg(feature = "tokio")]
fn check_stage_pipes(
    spec: &PipelineSpec,
    pipes: &BTreeMap<String, PipeHandle>,
) -> Result<(), ProximaError> {
    for stage in &spec.stages {
        if let StageBody::Pipe { pipe, .. } = &stage.body
            && !pipes.contains_key(pipe)
        {
            return Err(ProximaError::Config(format!(
                "stage `{}` uses unknown pipe `{pipe}`",
                stage.name
            )));
        }
    }
    Ok(())
}

#[cfg(feature = "tokio")]
fn check_output_stage(spec: &PipelineSpec, output: &PipelineOutput) -> Result<(), ProximaError> {
    let names: &[String] = match output {
        PipelineOutput::Stage(name) => std::slice::from_ref(name),
        PipelineOutput::FirstOf(names) => names,
    };
    match names
        .iter()
        .find(|name| !spec.stages.iter().any(|stage| &stage.name == *name))
    {
        None => Ok(()),
        Some(name) => Err(ProximaError::Config(format!(
            "`pipeline.output` must name a stage; `{name}` is not one"
        ))),
    }
}

/// The pipe a `pipeline` spec builds: request body JSON is the pipeline
/// input, the response is the `output` stage's value.
#[cfg(feature = "tokio")]
struct PipelinePipe {
    sink: DynRecordingSink,
    pipes: BTreeMap<String, PipeHandle>,
    spec: PipelineSpec,
    guards: BTreeMap<String, Arc<Program>>,
    output: PipelineOutput,
}

#[cfg(feature = "tokio")]
impl PipelinePipe {
    fn executor(&self) -> PipelineExecutor {
        PipelineExecutor::new(self.sink.clone())
            .with_pipes(self.pipes.clone())
            .with_guards(self.guards.clone())
    }

    async fn respond(&self, request: Request<Bytes>) -> Result<Response<Bytes>, ProximaError> {
        let (_, body) = request.body_bytes().await?;
        let input = match parse_pipeline_input(&body) {
            Ok(input) => input,
            Err(err) => {
                return Ok(Response::new(400).with_body(format!("pipeline input: {err}")));
            }
        };
        let report = self
            .executor()
            .run_with_input(self.spec.clone(), input)
            .await?;
        Ok(render_pipeline_report(&report, &self.output))
    }
}

#[cfg(feature = "tokio")]
fn parse_pipeline_input(body: &[u8]) -> Result<Value, serde_json::Error> {
    if body.is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_slice(body)
}

#[cfg(feature = "tokio")]
fn render_pipeline_report(report: &PipelineRunReport, output: &PipelineOutput) -> Response<Bytes> {
    if let PipelineOutcome::Failed { reason } = &report.outcome {
        return Response::new(502).with_body(reason.clone());
    }
    match output {
        PipelineOutput::Stage(name) => render_stage_output(report, name),
        PipelineOutput::FirstOf(names) => {
            match names.iter().find(|name| report.outputs.contains_key(*name)) {
                Some(name) => render_stage_output(report, name),
                None => Response::new(502)
                    .with_body(format!("no output stage ran: {}", names.join(", "))),
            }
        }
    }
}

#[cfg(feature = "tokio")]
fn render_stage_output(report: &PipelineRunReport, name: &str) -> Response<Bytes> {
    match report.outputs.get(name).map(serde_json::to_vec) {
        Some(Ok(bytes)) => Response::ok(bytes),
        _ => Response::new(502).with_body(format!("stage `{name}` produced no output")),
    }
}

#[cfg(feature = "tokio")]
impl SendPipe for PipelinePipe {
    type In = Request<Bytes>;
    type Out = Response<Bytes>;
    type Err = ProximaError;

    fn call(
        &self,
        request: Request<Bytes>,
    ) -> impl Future<Output = Result<Response<Bytes>, ProximaError>> + Send {
        self.respond(request)
    }
}

/// Wraps `handle` with every middleware declared on `spec`, in the canonical
/// outer-to-inner: rate_limit (gates ingress) > transform > retry >
/// `[[middleware]]` entries in declaration order > write_back. Plugin
/// middleware only loads via the `[[middleware]]` array.
async fn apply_middleware_stack(
    mut handle: PipeHandle,
    spec: &Value,
    context: &LoadContext,
) -> Result<PipeHandle, ProximaError> {
    if let Some(retry_spec) = spec.get("retry") {
        let factory = context.registry.get("retry")?;
        handle = factory.build(retry_spec, Some(handle)).await?;
    }
    if let Some(transform_spec) = spec.get("transform") {
        let factory = context.registry.get("transform")?;
        handle = factory.build(transform_spec, Some(handle)).await?;
    }
    if let Some(rate_limit_spec) = spec.get("rate_limit") {
        let factory = context.registry.get("rate_limit")?;
        handle = factory.build(rate_limit_spec, Some(handle)).await?;
    }
    if let Some(middlewares) = spec.get("middleware").and_then(Value::as_array) {
        for entry in middlewares.iter().rev() {
            let mw_type = entry.get("type").and_then(Value::as_str).ok_or_else(|| {
                ProximaError::Config("[[middleware]] entries require `type`".into())
            })?;
            let factory = context.registry.get(mw_type)?;
            let anchored = context.anchor_spec(entry, factory.as_ref());
            handle = factory.build(&anchored, Some(handle)).await?;
        }
    }
    Ok(handle)
}

fn build_selection(spec: Option<&Value>) -> Result<SelectionHandle, ProximaError> {
    let Some(value) = spec else {
        return Ok(Arc::new(Fallthrough::miss_on_no_data()));
    };
    let algorithm = value
        .get("algorithm")
        .and_then(Value::as_str)
        .unwrap_or("fallthrough");
    match algorithm {
        "fallthrough" => {
            let policy = parse_miss_policy(value)?;
            Ok(Arc::new(Fallthrough::new(policy)))
        }
        "round_robin" => Ok(Arc::new(RoundRobin::default())),
        "least_conn" => Ok(Arc::new(LeastConn)),
        "weighted_round_robin" => Ok(Arc::new(WeightedRoundRobin::default())),
        "weighted_least_connections" | "weighted_least_conn" => Ok(Arc::new(WeightedLeastConn)),
        other => Err(ProximaError::Config(format!(
            "unknown selection algorithm '{other}'"
        ))),
    }
}

fn parse_miss_policy(spec: &Value) -> Result<MissPolicy, ProximaError> {
    let mut policy = MissPolicy::fallthrough_default();
    if let Some(miss_on) = spec.get("miss_on").and_then(Value::as_array) {
        policy.on_no_data = false;
        for entry in miss_on {
            let text = entry
                .as_str()
                .ok_or_else(|| ProximaError::Config("`miss_on` entries must be strings".into()))?;
            match text {
                "no_data" => policy.on_no_data = true,
                "5xx" => {
                    for status in 500..=599 {
                        policy.on_status.push(status);
                    }
                }
                "404" => policy.on_status.push(404),
                "timeout" | "connection_refused" | "connection_reset" => policy.on_error = true,
                other => {
                    if let Ok(status) = other.parse::<u16>() {
                        policy.on_status.push(status);
                        continue;
                    }
                    return Err(ProximaError::Config(format!(
                        "unknown miss_on value '{other}'"
                    )));
                }
            }
        }
    }
    Ok(policy)
}

fn parse_write_back_targets(
    spec: &Value,
    upstreams: &[BuiltUpstream],
) -> Result<Vec<WriteBackTarget>, ProximaError> {
    let mut targets = Vec::new();
    let Some(write_back) = spec.get("write_back").and_then(Value::as_array) else {
        return Ok(targets);
    };
    for entry in write_back {
        let target = parse_write_back_entry(entry, upstreams)?;
        targets.push(target);
    }
    Ok(targets)
}

fn parse_write_back_entry(
    entry: &Value,
    upstreams: &[BuiltUpstream],
) -> Result<WriteBackTarget, ProximaError> {
    let array = entry.as_array().ok_or_else(|| {
        ProximaError::Config("write_back entries must be `[from_index, to_index]` arrays".into())
    })?;
    if array.len() != 2 {
        return Err(ProximaError::Config(
            "write_back entries must have exactly two elements".into(),
        ));
    }
    let from_index = resolve_upstream_index(&array[0], upstreams)?;
    let to_index = resolve_upstream_index(&array[1], upstreams)?;
    let _ = from_index;
    let target = upstreams
        .get(to_index)
        .ok_or_else(|| ProximaError::Config("write_back index out of range".into()))?;
    let backend = target.kv_backend.clone().ok_or_else(|| {
        ProximaError::Config("write_back target must be a kv-typed upstream".into())
    })?;
    Ok(WriteBackTarget::new(backend, target.label.clone()))
}

fn resolve_upstream_index(
    value: &Value,
    upstreams: &[BuiltUpstream],
) -> Result<usize, ProximaError> {
    if let Some(index) = value.as_u64() {
        return Ok(index as usize);
    }
    if let Some(name) = value.as_str()
        && let Some(position) = upstreams.iter().position(|item| item.label == name)
    {
        return Ok(position);
    }
    Err(ProximaError::Config(format!(
        "write_back reference '{value}' must be an integer index or a known upstream name"
    )))
}

struct DispatchPipe {
    upstreams: Vec<UpstreamRef>,
    selection: SelectionHandle,
}

impl DispatchPipe {
    // `_parent_label` is no longer stored (TARGET 3 — served-Pipe naming
    // now lives at the mount-site label, not the handle); kept as a
    // parameter so call sites read the same at the construction site.
    fn new(upstreams: Vec<UpstreamRef>, selection: SelectionHandle, _parent_label: &str) -> Self {
        Self {
            upstreams,
            selection,
        }
    }
}

impl SendPipe for DispatchPipe {
    type In = Request<Bytes>;
    type Out = Response<Bytes>;
    type Err = ProximaError;

    fn call(
        &self,
        request: Request<Bytes>,
    ) -> impl Future<Output = Result<Response<Bytes>, ProximaError>> + Send {
        let selection = self.selection.clone();
        let upstreams = self.upstreams.clone();
        let telemetry = request.context.telemetry.clone();
        let context_labels = request.context.metric_labels(&[]);
        let deadline = request.context.deadline;
        async move {
            let dispatch_future = async {
                let outcome = selection.dispatch_dyn(&upstreams, request).await?;
                for reason in &outcome.fallthroughs {
                    let labels = with_extra(&context_labels, "reason", &format!("{reason:?}"));
                    telemetry.counter_inc("proxima.selection.fallthroughs_total", &labels, 1);
                }
                Ok::<_, ProximaError>(outcome.response)
            };
            match deadline {
                Some(deadline) => {
                    let now = proxima_core::time::now();
                    if deadline <= now {
                        return Err(ProximaError::Timeout(std::time::Duration::ZERO));
                    }
                    let remaining = deadline - now;
                    match proxima_core::time::timeout(remaining, dispatch_future).await {
                        Ok(result) => result,
                        Err(_) => Err(ProximaError::Timeout(remaining)),
                    }
                }
                None => dispatch_future.await,
            }
        }
    }
}

fn with_extra(base: &crate::telemetry::Labels, key: &str, value: &str) -> crate::telemetry::Labels {
    let mut pairs: Vec<(String, String)> = base.entries().to_vec();
    pairs.push((key.to_string(), value.to_string()));
    let pair_refs: Vec<(&str, &str)> = pairs
        .iter()
        .map(|(name, value)| (name.as_str(), value.as_str()))
        .collect();
    crate::telemetry::Labels::from_pairs(&pair_refs)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use serde_json::json;

    // The bug fix, proven decisively: a `LoadContext` whose registry carries
    // ONLY the `h3-native` factory (no `"http"` factory at all). Before this
    // fix, `.http(url).quic()` never forwarded `transport`, so `build_pipe`
    // always looked up `"http"` regardless — that path would fail here with
    // "no factory named 'http'". Success is only possible because the
    // `transport == "quic"` branch dispatches to the registered `h3-native`
    // factory instead — asserting the resolved factory, not just that the
    // spec compiles.
    #[cfg(all(
        feature = "h3-native-upstream",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    #[proxima::test]
    async fn quic_transport_dispatches_through_h3_native_not_the_ordinary_http_factory() {
        let registry = Arc::new(PipeFactoryRegistry::new());
        registry
            .register(Arc::new(
                crate::upstreams::h3_native::H3NativeUpstreamFactory::new(),
            ))
            .expect("register h3-native");
        let context = LoadContext {
            registry,
            source_registry: Arc::new(proxima_primitives::pipe::SourceFactoryRegistry::new()),
            #[cfg(feature = "recording")]
            recording_spigot: crate::recording::deferred_runtime(),
            #[cfg(feature = "recording")]
            recording_source_registry: Arc::new(
                default_recording_source_registry().expect("recording registry"),
            ),
            codec_registry: Arc::new(default_codec_registry().expect("codec registry")),
            config_formats: Arc::new(default_config_format_registry().expect("config formats")),
            schemas: Arc::new(SchemaRegistry::new()),
            log_buffers: Arc::new(LogBufferRegistry::new()),
            telemetry: Arc::new(NoopTelemetry),
            metrics: None,
            http_client: new_http_client_handle(),
            config_dir: None,
        };
        let outcome = load(
            json!({"http": "https://127.0.0.1:4433", "transport": "quic"}),
            &context,
        )
        .await;
        let error_text = outcome.as_ref().err().map(ToString::to_string);
        assert!(
            outcome.is_ok(),
            ".http(url).quic() must dispatch through the registered h3-native factory \
             (no \"http\" factory exists in this context to silently fall back to): {error_text:?}"
        );
    }

    #[test]
    fn canonical_h3_forwards_the_fields_h3_native_config_reads() {
        let full = json!({
            "http": "https://127.0.0.1:4433",
            "server_name": "example.com",
            "insecure": true,
            "timeout_ms": 1500,
            "name": "ignored-on-this-side",
        });
        let canonical = canonical_h3(&full["http"], &full).expect("canonical_h3");
        assert_eq!(canonical["url"], "https://127.0.0.1:4433");
        assert_eq!(canonical["server_name"], "example.com");
        assert_eq!(canonical["insecure"], true);
        assert_eq!(canonical["timeout_ms"], 1500);
        assert!(
            canonical.get("name").is_none(),
            "canonical_h3 forwards only the h3-native config fields, not the http ones"
        );
    }

    #[test]
    fn canonical_http_forwards_transport_now() {
        let full = json!({
            "http": "http://example.test",
            "transport": "tls",
            "tls_client": {"root_source": "native", "ca_bundle_paths": ["corp.pem"]}
        });
        let canonical = canonical_http(&full["http"], &full).expect("canonical_http");
        assert_eq!(canonical["transport"], "tls");
        assert_eq!(canonical["tls_client"]["root_source"], "native");
        assert_eq!(canonical["tls_client"]["ca_bundle_paths"][0], "corp.pem");
    }

    #[proxima::test]
    async fn load_inline_kv_cache_returns_kv_upstream_handle() {
        let context = LoadContext::with_default_registry().expect("ctx");
        let handle = load(
            json!({"kv": "cache", "ttl": "1h", "max_entries": 100, "name": "echo-cache"}),
            &context,
        )
        .await
        .expect("load");
        // the raw handle no longer carries a queryable name (TARGET 3);
        // a successful load is the behavioral proof.
        let _ = &handle;
    }

    // matches default_pipe_factory_registry's "http" factory availability:
    // prime on unix, or hyper as the fallback wire.
    #[cfg(any(
        all(
            any(unix, windows),
            feature = "http-prime-deps",
            feature = "runtime-prime"
        ),
        feature = "http-hyper"
    ))]
    #[proxima::test]
    async fn load_inline_http_returns_named_handle() {
        let context = LoadContext::with_default_registry().expect("ctx");
        let handle = load(
            json!({"http": "http://example.test", "name": "echo"}),
            &context,
        )
        .await
        .expect("load");
        // see load_inline_kv_cache_returns_kv_upstream_handle above.
        let _ = &handle;
    }

    #[cfg(any(
        all(
            any(unix, windows),
            feature = "http-prime-deps",
            feature = "runtime-prime"
        ),
        feature = "http-hyper"
    ))]
    #[proxima::test]
    async fn load_composed_with_cache_then_origin_returns_dispatch_pipe() {
        let context = LoadContext::with_default_registry().expect("ctx");
        let spec = json!({
            "name": "cached_test",
            "upstreams": [
                {"kv": "cache", "ttl": "1h", "max_entries": 100, "name": "cache"},
                {"http": "http://example.test", "name": "origin"},
            ],
            "select": {"algorithm": "fallthrough", "miss_on": ["no_data"]},
            "write_back": [["origin", "cache"]],
        });
        let handle = load(spec, &context).await.expect("load");
        // see load_inline_kv_cache_returns_kv_upstream_handle above.
        let _ = &handle;
    }

    #[cfg(any(
        all(
            any(unix, windows),
            feature = "http-prime-deps",
            feature = "runtime-prime"
        ),
        feature = "http-hyper"
    ))]
    #[proxima::test]
    async fn write_back_index_out_of_range_errors() {
        let context = LoadContext::with_default_registry().expect("ctx");
        let spec = json!({
            "upstreams": [{"kv": "cache", "max_entries": 100}, {"http": "http://example.test"}],
            "write_back": [[0, 5]],
        });
        let outcome = load(spec, &context).await;
        assert!(matches!(outcome, Err(ProximaError::Config(_))));
    }

    #[cfg(any(
        all(
            any(unix, windows),
            feature = "http-prime-deps",
            feature = "runtime-prime"
        ),
        feature = "http-hyper"
    ))]
    #[proxima::test]
    async fn write_back_to_non_kv_target_errors() {
        let context = LoadContext::with_default_registry().expect("ctx");
        let spec = json!({
            "upstreams": [{"http": "http://a.test"}, {"http": "http://b.test"}],
            "write_back": [[0, 1]],
        });
        let outcome = load(spec, &context).await;
        assert!(matches!(outcome, Err(ProximaError::Config(_))));
    }

    #[proxima::test]
    async fn declarative_middleware_array_dispatches_through_registry() {
        use crate::pipe::{PipeHandle, into_handle};
        use crate::pipe_factory::PipeFactory;
        use crate::request::{Request, Response};
        use std::pin::Pin;
        use std::sync::Arc;

        struct StampHeader {
            name: String,
        }

        impl PipeFactory for StampHeader {
            fn name(&self) -> &str {
                &self.name
            }

            fn build(
                &self,
                spec: &Value,
                inner: Option<PipeHandle>,
            ) -> Pin<Box<dyn Future<Output = Result<PipeHandle, ProximaError>> + Send + '_>>
            {
                let header_name = spec
                    .get("header")
                    .and_then(Value::as_str)
                    .unwrap_or("x-stamp")
                    .to_string();
                let header_value = spec
                    .get("value")
                    .and_then(Value::as_str)
                    .unwrap_or("set")
                    .to_string();
                Box::pin(async move {
                    let inner = inner.ok_or_else(|| {
                        ProximaError::Config("stamp requires an inner pipe".into())
                    })?;
                    struct Stamper {
                        inner: PipeHandle,
                        header_name: String,
                        header_value: String,
                    }
                    impl SendPipe for Stamper {
                        type In = Request<Bytes>;
                        type Out = Response<Bytes>;
                        type Err = ProximaError;

                        fn call(
                            &self,
                            request: Request<Bytes>,
                        ) -> impl Future<Output = Result<Response<Bytes>, ProximaError>>
                        {
                            let inner = self.inner.clone();
                            let header_name = self.header_name.clone();
                            let header_value = self.header_value.clone();
                            async move {
                                let response = SendPipe::call(&inner, request).await?;
                                Ok(response.with_header(header_name, header_value))
                            }
                        }
                    }
                    Ok(into_handle(Stamper {
                        inner,
                        header_name,
                        header_value,
                    }))
                })
            }
        }

        let context = LoadContext::with_default_registry().expect("ctx");
        context
            .registry
            .register(Arc::new(StampHeader {
                name: "stamp".into(),
            }))
            .expect("register stamp");
        let spec = json!({
            "name": "stamped",
            "upstreams": [{"synth": {"status": 200, "body": "ok"}}],
            "middleware": [
                {"type": "stamp", "header": "x-outer", "value": "outer"},
                {"type": "stamp", "header": "x-inner", "value": "inner"},
            ],
        });
        let handle = load(spec, &context).await.expect("load");
        let request = Request::builder()
            .method("GET")
            .path("/")
            .build()
            .expect("request");
        let response = SendPipe::call(&handle, request).await.expect("call");
        assert_eq!(response.metadata.get_str("x-outer"), Some("outer"));
        assert_eq!(response.metadata.get_str("x-inner"), Some("inner"));
    }

    #[proxima::test]
    async fn unknown_middleware_type_returns_registry_error() {
        let context = LoadContext::with_default_registry().expect("ctx");
        let spec = json!({
            "name": "broken",
            "upstreams": [{"synth": {"status": 200, "body": "ok"}}],
            "middleware": [{"type": "definitely-not-registered"}],
        });
        let outcome = load(spec, &context).await;
        assert!(matches!(
            outcome,
            Err(ProximaError::RegistryKind(
                proxima_core::RegistryError::NotRegistered { .. }
            ))
        ));
    }

    #[cfg(any(
        all(
            any(unix, windows),
            feature = "http-prime-deps",
            feature = "runtime-prime"
        ),
        feature = "http-hyper"
    ))]
    #[proxima::test]
    async fn write_back_by_name_resolves_via_upstream_label() {
        let context = LoadContext::with_default_registry().expect("ctx");
        let spec = json!({
            "name": "by-name",
            "upstreams": [
                {"kv": "cache", "max_entries": 100, "name": "hot"},
                {"http": "http://example.test", "name": "origin"},
            ],
            "select": {"algorithm": "fallthrough"},
            "write_back": [["origin", "hot"]],
        });
        let handle = load(spec, &context).await.expect("load");
        // see load_inline_kv_cache_returns_kv_upstream_handle above.
        let _ = &handle;
    }

    use proxima_config::{ConfigFormatFactory, TomlConfigFormat};

    fn reads_fixture(raw: &str) -> Value {
        TomlConfigFormat.parse(raw).expect("fixture parses as toml")
    }

    fn two_upstreams(primary_label: &str) -> (Vec<BuiltUpstream>, Arc<dyn KvHandle>) {
        let backend = build_kv_cache(&json!({"max_entries": 10})).expect("kv cache");
        let cache: Arc<dyn KvHandle> = backend.clone();
        let handle =
            |kv: Arc<crate::upstreams::kv_cache::KvCache>| into_handle(KvUpstream::new(kv));
        let primary = BuiltUpstream {
            handle: handle(backend.clone()),
            kv_backend: None,
            label: primary_label.into(),
        };
        let second = BuiltUpstream {
            handle: handle(backend),
            kv_backend: Some(cache.clone()),
            label: "cache".into(),
        };
        (vec![primary, second], cache)
    }

    struct RecordingMiddleware {
        seen: Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl crate::pipe_factory::PipeFactory for RecordingMiddleware {
        fn name(&self) -> &str {
            "retry"
        }

        fn build(
            &self,
            spec: &Value,
            inner: Option<PipeHandle>,
        ) -> Pin<Box<dyn Future<Output = Result<PipeHandle, ProximaError>> + Send + '_>> {
            let kind = spec.get("type").and_then(Value::as_str).map(str::to_string);
            self.seen.lock().expect("seen lock").extend(kind);
            Box::pin(async move { inner.ok_or_else(|| ProximaError::Config("no inner".into())) })
        }
    }

    fn recording_context(seen: Arc<std::sync::Mutex<Vec<String>>>) -> LoadContext {
        let mut context = LoadContext::with_default_registry().expect("ctx");
        let registry = Arc::new(PipeFactoryRegistry::new());
        registry
            .register(Arc::new(SynthPipeFactory))
            .expect("register synth");
        registry
            .register(Arc::new(RecordingMiddleware { seen }))
            .expect("register retry");
        context.registry = registry;
        context
    }

    async fn applied_middleware(raw: &str) -> Vec<String> {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let context = recording_context(seen.clone());
        load(reads_fixture(raw), &context).await.expect("load");
        let applied = seen.lock().expect("seen lock");
        applied.clone()
    }

    fn get_request(path: &str) -> Request<Bytes> {
        Request::builder()
            .method("GET")
            .path(path)
            .build()
            .expect("request")
    }

    async fn body_text(handle: &PipeHandle) -> String {
        let response = SendPipe::call(handle, get_request("/"))
            .await
            .expect("call");
        let body = response.collect_body().await.expect("body");
        String::from_utf8(body.to_vec()).expect("utf8")
    }

    async fn first_four_bodies(raw: &str) -> String {
        let context = LoadContext::with_default_registry().expect("ctx");
        let handle = load(reads_fixture(raw), &context).await.expect("load");
        let mut seen = String::new();
        for _ in 0..4 {
            seen.push_str(&body_text(&handle).await);
        }
        seen
    }

    #[proxima::test]
    async fn ctl_format_read_middleware_absent() {
        let applied = applied_middleware(include_str!(
            "../tests/fixtures/config_formats/reads/middleware_absent.toml"
        ))
        .await;
        assert!(applied.is_empty(), "applied {applied:?}");
    }

    #[proxima::test]
    async fn ctl_format_read_middleware_typed() {
        let applied = applied_middleware(include_str!(
            "../tests/fixtures/config_formats/reads/middleware_typed.toml"
        ))
        .await;
        assert_eq!(applied, vec!["retry".to_string()]);
    }

    #[proxima::test]
    async fn ctl_format_read_middleware_wrong_typed() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let context = recording_context(seen);
        let value = reads_fixture(include_str!(
            "../tests/fixtures/config_formats/reads/middleware_wrong_typed.toml"
        ));
        let handle = load(json!({"synth": {"status": 200, "body": "ok"}}), &context)
            .await
            .expect("inner");
        let err = apply_middleware_stack(handle, &value, &context)
            .await
            .err()
            .expect("entry check errs");
        assert_eq!(
            err.to_string(),
            "config: [[middleware]] entries require `type`"
        );
    }

    #[test]
    fn ctl_format_read_miss_on_absent() {
        let value = reads_fixture(include_str!(
            "../tests/fixtures/config_formats/reads/miss_on_absent.toml"
        ));
        let policy = parse_miss_policy(&value).expect("policy");
        let default = MissPolicy::fallthrough_default();
        assert_eq!(policy.on_no_data, default.on_no_data);
        assert_eq!(policy.on_status, default.on_status);
        assert_eq!(policy.on_error, default.on_error);
        assert!(policy.on_no_data, "default is miss on no_data");
    }

    #[test]
    fn ctl_format_read_miss_on_typed() {
        let value = reads_fixture(include_str!(
            "../tests/fixtures/config_formats/reads/miss_on_typed.toml"
        ));
        let policy = parse_miss_policy(&value).expect("policy");
        assert!(policy.on_no_data);
        assert!(policy.on_status.is_empty());
        assert!(!policy.on_error);
    }

    #[test]
    fn ctl_format_read_miss_on_wrong_typed() {
        let value = reads_fixture(include_str!(
            "../tests/fixtures/config_formats/reads/miss_on_wrong_typed.toml"
        ));
        let err = parse_miss_policy(&value).expect_err("entry check errs");
        assert_eq!(err.to_string(), "config: `miss_on` entries must be strings");
    }

    #[test]
    fn ctl_format_read_write_back_absent() {
        let value = reads_fixture(include_str!(
            "../tests/fixtures/config_formats/reads/write_back_absent.toml"
        ));
        let (upstreams, _) = two_upstreams("primary");
        let targets = parse_write_back_targets(&value, &upstreams).expect("targets");
        assert!(targets.is_empty());
    }

    #[test]
    fn ctl_format_read_write_back_typed() {
        let value = reads_fixture(include_str!(
            "../tests/fixtures/config_formats/reads/write_back_typed.toml"
        ));
        let (upstreams, cache) = two_upstreams("primary");
        let targets = parse_write_back_targets(&value, &upstreams).expect("targets");
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].label, "cache");
        assert!(Arc::ptr_eq(&targets[0].backend, &cache));
    }

    #[test]
    fn ctl_format_read_1182_typed() {
        let value = reads_fixture(include_str!(
            "../tests/fixtures/config_formats/reads/1182_typed.toml"
        ));
        let (upstreams, cache) = two_upstreams("primary");
        let target = parse_write_back_entry(&value["entry"], &upstreams).expect("target");
        assert_eq!(target.label, "cache");
        assert!(Arc::ptr_eq(&target.backend, &cache));
    }

    #[test]
    fn ctl_format_read_1206_typed() {
        let value = reads_fixture(include_str!(
            "../tests/fixtures/config_formats/reads/1206_typed.toml"
        ));
        let (upstreams, _) = two_upstreams("primary");
        assert_eq!(
            resolve_upstream_index(&value["idx"], &upstreams).expect("index"),
            1
        );
    }

    #[test]
    fn ctl_format_read_1206_label_typed() {
        let value = reads_fixture(include_str!(
            "../tests/fixtures/config_formats/reads/1206_label_typed.toml"
        ));
        let (upstreams, _) = two_upstreams("1");
        assert_eq!(
            resolve_upstream_index(&value["idx"], &upstreams).expect("index"),
            0
        );
    }

    #[cfg(feature = "tokio")]
    #[test]
    fn ctl_format_read_stage_output_typed() {
        let value = reads_fixture(include_str!(
            "../tests/fixtures/config_formats/reads/stage_output_typed.toml"
        ));
        let output = parse_pipeline_output(value.get("out")).expect("output");
        assert_eq!(output, PipelineOutput::Stage("b".into()));
    }

    #[proxima::test]
    async fn ctl_format_read_upstreams_typed() {
        let context = LoadContext::with_default_registry().expect("ctx");
        let value = reads_fixture(include_str!(
            "../tests/fixtures/config_formats/reads/upstreams_typed.toml"
        ));
        // the label is observable only through write_back resolving it by name
        load(value, &context).await.expect("label `a` resolves");
    }

    #[proxima::test]
    async fn ctl_format_read_list_mode_absent() {
        let context = LoadContext::with_default_registry().expect("ctx");
        let value = reads_fixture(include_str!(
            "../tests/fixtures/config_formats/reads/list_mode_absent.toml"
        ));
        let handle = load(value, &context).await.expect("load");
        let outcome = SendPipe::call(&handle, get_request("/")).await;
        assert!(matches!(outcome, Err(ProximaError::NoData)), "no list mode");
    }

    #[proxima::test]
    async fn ctl_format_read_list_mode_typed() {
        let context = LoadContext::with_default_registry().expect("ctx");
        let value = reads_fixture(include_str!(
            "../tests/fixtures/config_formats/reads/list_mode_typed.toml"
        ));
        let handle = load(value, &context).await.expect("load");
        assert_eq!(body_text(&handle).await, "[]");
    }

    #[proxima::test]
    async fn ctl_format_read_weight_absent() {
        let bodies = first_four_bodies(include_str!(
            "../tests/fixtures/config_formats/reads/weight_absent.toml"
        ))
        .await;
        assert_eq!(bodies.matches('a').count(), 2, "bodies {bodies}");
    }

    #[proxima::test]
    async fn ctl_format_read_weight_typed() {
        let bodies = first_four_bodies(include_str!(
            "../tests/fixtures/config_formats/reads/weight_typed.toml"
        ))
        .await;
        assert_eq!(bodies.matches('a').count(), 3, "bodies {bodies}");
    }
}
