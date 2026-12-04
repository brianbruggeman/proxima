use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use serde_json::Value;
// tokio-free async-init cell (async_lock-backed) — this is the one async
// OnceCell site in the crate, and the prime hot path must not touch a tokio
// primitive. unconditional, not gated behind `sync-wrappers`.
use proxima_primitives::sync::OnceCell;

use proxima_primitives::pipe::SendPipe;

#[cfg(all(
    any(unix, windows),
    feature = "http-prime-deps",
    feature = "runtime-prime"
))]
use proxima_http::http1::{parse_h1_upstream_url, prime_upstream::parse_proxy};

use crate::IntoHeaderBytes;
#[cfg(any(
    feature = "tokio-runtime",
    all(
        feature = "runtime-prime-executor",
        feature = "runtime-prime-inbox-alloc",
        feature = "runtime-prime-reactor",
        feature = "runtime-prime-bgpool"
    )
))]
use crate::body::ResponseStream;
use crate::client::request::RequestBuilder;
use crate::error::ProximaError;
use crate::load::{LoadContext, Spec, load};
use crate::pipe::PipeHandle;
use crate::pipe::method::Method;
use crate::pipe_factory::PipeFactory;
#[cfg(any(
    feature = "tokio-runtime",
    all(
        feature = "runtime-prime-executor",
        feature = "runtime-prime-inbox-alloc",
        feature = "runtime-prime-reactor",
        feature = "runtime-prime-bgpool"
    )
))]
use crate::runtime::Runtime;

/// Spec-driven client. The upstream is configured via the spec
/// (`from_value`) or the fluent builder (`Client::builder().http(..)`); the
/// execution runtime is optional — inject one with `.runtime(..)`, or the
/// client self-contains a shared prime runtime so `send()` works from any
/// thread whether or not the caller is already on a prime worker.
#[derive(Clone)]
pub struct Client {
    inner: Arc<Inner>,
}

struct Inner {
    spec: Value,
    handle: OnceCell<PipeHandle>,
    /// a pre-composed handle injected via [`Client::from_handle`]; when set,
    /// dispatch goes straight to it and the spec is never loaded (the in-process
    /// `from_pipe` test/embedding seam).
    injected: Option<PipeHandle>,
    /// factories registered on top of the default set, so a protocol defined
    /// OUTSIDE this crate (kafka, redis, a private wire) is reachable through
    /// the same `Client` — the extensibility half of "ergonomic AND extensible".
    extra_factories: Vec<Arc<dyn PipeFactory>>,
    /// runtime to dispatch `send()` onto when the caller is NOT already on a
    /// thread that can host the transport's reactor. prime fallback is a
    /// process-shared prime runtime; the tokio path requires this injected
    /// runtime (e.g. `TokioPerCoreRuntime::from_handle`), else it dials inline.
    #[cfg(any(
        feature = "tokio-runtime",
        all(
            feature = "runtime-prime-executor",
            feature = "runtime-prime-inbox-alloc",
            feature = "runtime-prime-reactor",
            feature = "runtime-prime-bgpool"
        )
    ))]
    runtime: Option<Arc<dyn Runtime>>,
}

impl Client {
    /// Build from an inline spec; handle is materialized lazily on first
    /// `send()` so this stays sync.
    pub fn from_value(spec: Value) -> Result<Self, ProximaError> {
        check_prime_http_spec(&spec)?;
        Ok(Self {
            inner: Arc::new(Inner {
                spec,
                handle: OnceCell::new(),
                injected: None,
                extra_factories: Vec::new(),
                #[cfg(any(
                    feature = "tokio-runtime",
                    all(
                        feature = "runtime-prime-executor",
                        feature = "runtime-prime-inbox-alloc",
                        feature = "runtime-prime-reactor",
                        feature = "runtime-prime-bgpool"
                    )
                ))]
                runtime: None,
            }),
        })
    }

    /// Build a client that dispatches straight to an in-process
    /// [`Handler`](crate::pipe::Handler) — a mounted App, a fake daemon, or any composed
    /// handle — with no spec resolution and no socket. The native way to
    /// drive a server with the real `Client` in one process (tests, embedding);
    /// pairs with [`into_handle`](crate::pipe::into_handle) on the serve side.
    pub fn from_pipe(
        pipe: impl crate::pipe::Handler<
            In = crate::request::Request<Bytes>,
            Out = crate::request::Response<Bytes>,
        > + 'static,
    ) -> Self {
        Self::from_handle(crate::pipe::into_handle(pipe))
    }

    /// Build a client bound to an already-composed [`PipeHandle`] — the
    /// lower-level half of [`from_pipe`](Self::from_pipe) for callers that already
    /// hold a handle. Dispatch calls the handle directly; no transport is loaded.
    pub fn from_handle(handle: PipeHandle) -> Self {
        Self {
            inner: Arc::new(Inner {
                spec: Value::Null,
                handle: OnceCell::new(),
                injected: Some(handle),
                extra_factories: Vec::new(),
                #[cfg(any(
                    feature = "tokio-runtime",
                    all(
                        feature = "runtime-prime-executor",
                        feature = "runtime-prime-inbox-alloc",
                        feature = "runtime-prime-reactor",
                        feature = "runtime-prime-bgpool"
                    )
                ))]
                runtime: None,
            }),
        }
    }

    /// Point a client straight at an HTTP(S) base url — the one-liner over
    /// `Client::builder().http(url).build()` / `from_value({"http": url})`.
    /// The backend (prime h1 by default) resolves through the same registry
    /// as every other spec, so the body streams lazily. Reach for `builder()`
    /// when you also need a proxy, retry, or an injected runtime.
    ///
    /// The url is taken as bytes: a `&'static str` or a moved `String` is not
    /// copied at the call. It is checked as UTF-8 and parsed once, here, so a
    /// malformed url is refused now rather than at the first request. A
    /// borrowed non-static `&str` needs `.to_owned()`.
    pub fn http(url: impl Into<Bytes>) -> Result<Self, ProximaError> {
        let bytes: Bytes = url.into();
        let mut spec = serde_json::Map::new();
        spec.insert("http".to_string(), Value::from(url_str("http", &bytes)?));
        Self::from_value(Value::Object(spec))
    }

    /// Like [`http`](Self::http) but composes the `Discard` response preset:
    /// the prime h1 backend drains each response body to the keep-alive
    /// boundary and copies only framing headers — never materializing the
    /// payload. The one-liner for a load generator / liveness prober that
    /// cares about completion, not content. Maps to the spec
    /// `{"http": url, "response": {"body": "drain", "headers": "framing"}}`.
    pub fn http_discard(url: impl Into<Bytes>) -> Result<Self, ProximaError> {
        let bytes: Bytes = url.into();
        let mut spec = serde_json::Map::new();
        spec.insert(
            "http".to_string(),
            Value::from(url_str("http_discard", &bytes)?),
        );
        spec.insert(
            "response".to_string(),
            serde_json::json!({ "body": "drain", "headers": "framing" }),
        );
        Self::from_value(Value::Object(spec))
    }

    /// Fluent builder: `Client::builder().http(url).runtime(rt).build()`.
    /// `runtime` is optional.
    #[must_use]
    pub fn builder() -> ClientBuilder {
        ClientBuilder::default()
    }

    pub fn from_sugar(value: Value) -> Result<Self, ProximaError> {
        Self::from_value(crate::sugar::desugar(value)?)
    }

    pub async fn from_path(path: impl AsRef<Path>) -> Result<Self, ProximaError> {
        // one-shot config load at construction time; blocking std::fs is
        // simplest and correct here (not a hot-path), and removes the only
        // reason this constructor needed tokio.
        let raw = std::fs::read_to_string(path.as_ref()).map_err(|err| {
            ProximaError::Io(std::io::Error::other(format!("read client config: {err}")))
        })?;
        let value: toml::Value = toml::from_str(&raw)
            .map_err(|err| ProximaError::Config(format!("client config toml: {err}")))?;
        let json = toml_to_json(value);
        Self::from_value(json)
    }

    pub fn call(&self, method: impl Into<Method>, path: impl IntoHeaderBytes) -> RequestBuilder {
        RequestBuilder::new(self.clone(), method, path)
    }

    /// `GET path` — sugar over [`call`](Self::call).
    pub fn get(&self, path: impl IntoHeaderBytes) -> RequestBuilder {
        self.call("GET", path)
    }

    /// `POST path` — sugar over [`call`](Self::call).
    pub fn post(&self, path: impl IntoHeaderBytes) -> RequestBuilder {
        self.call("POST", path)
    }

    /// `PUT path` — sugar over [`call`](Self::call).
    pub fn put(&self, path: impl IntoHeaderBytes) -> RequestBuilder {
        self.call("PUT", path)
    }

    /// `PATCH path` — sugar over [`call`](Self::call).
    pub fn patch(&self, path: impl IntoHeaderBytes) -> RequestBuilder {
        self.call("PATCH", path)
    }

    /// `DELETE path` — sugar over [`call`](Self::call).
    pub fn delete(&self, path: impl IntoHeaderBytes) -> RequestBuilder {
        self.call("DELETE", path)
    }

    /// `HEAD path` — sugar over [`call`](Self::call).
    pub fn head(&self, path: impl IntoHeaderBytes) -> RequestBuilder {
        self.call("HEAD", path)
    }

    pub(crate) async fn handle(&self) -> Result<PipeHandle, ProximaError> {
        if let Some(handle) = &self.inner.injected {
            return Ok(handle.clone());
        }
        // peek the cache before cloning — once the handle is built, every send
        // returns here with a single Arc clone, never re-cloning the spec +
        // factories just to build a closure `get_or_try_init` won't run.
        if let Some(handle) = self.inner.handle.get() {
            return Ok(handle.clone());
        }
        let spec = self.inner.spec.clone();
        let extra_factories = self.inner.extra_factories.clone();
        let handle = self
            .inner
            .handle
            .get_or_try_init(|| async move {
                let context = LoadContext::with_default_registry()?;
                // layer caller-supplied factories on top of the defaults so an
                // out-of-crate protocol resolves through the same `load()`.
                for factory in extra_factories {
                    context.registry.register(factory)?;
                }
                load(Spec::Inline(spec), &context).await
            })
            .await?;
        Ok(handle.clone())
    }

    /// The single dispatch seam every request goes through — shared by
    /// [`RequestBuilder::send`](crate::client::RequestBuilder::send) and the
    /// [`Handler`](crate::pipe::Handler) impl. On a prime worker, call the composed
    /// handle directly; off a worker (no `CURRENT_REACTOR`, so proxima's
    /// `TcpStream` can't construct here) hop onto the client's runtime via
    /// [`call_on_worker`](Self::call_on_worker). Composing `Client` as a transport
    /// stage therefore carries its own runtime, callable from any thread.
    pub(crate) async fn dispatch(
        &self,
        request: crate::request::Request<Bytes>,
    ) -> Result<crate::request::Response<Bytes>, ProximaError> {
        let handle = self.handle().await?;

        // tokio transport — a `"wire":"tokio"` upstream (default is prime), or a
        // tokio-only build. construct the stream where a tokio reactor is driven:
        // poll inline if already on one, else hop onto the injected runtime
        // (`from_handle`) or a process-shared tokio sidecar. the tokio-compat path
        // for systems that stay on tokio. checks the SAME conjunction as the
        // prime branch below, not just the bare `runtime-prime` feature — a
        // build missing one of prime's sub-features has no working prime
        // dispatch path even though `runtime-prime` itself is on, so it must
        // fall into this branch unconditionally rather than through to the
        // ungated `SendPipe::call` past both branches.
        #[cfg(feature = "tokio")]
        if self.wire_is_tokio()
            || cfg!(not(all(
                feature = "runtime-prime-executor",
                feature = "runtime-prime-inbox-alloc",
                feature = "runtime-prime-reactor",
                feature = "runtime-prime-bgpool"
            )))
        {
            if tokio::runtime::Handle::try_current().is_ok() {
                return SendPipe::call(&handle, request).await;
            }
            if let Some(runtime) = self.tokio_hop_runtime()? {
                return Self::hop_onto(runtime, handle, request).await;
            }
            return SendPipe::call(&handle, request).await;
        }

        // prime transport (default). gate matches `call_on_worker`'s: this
        // branch also calls `current_core` (needs executor + reactor +
        // inbox-alloc-or-dynamic per `prime::os::core_shard`'s own gate),
        // and that's a subset of the executor+inbox-alloc+reactor+bgpool
        // this block's other call, `call_on_worker`, requires.
        #[cfg(all(
            feature = "runtime-prime-executor",
            feature = "runtime-prime-inbox-alloc",
            feature = "runtime-prime-reactor",
            feature = "runtime-prime-bgpool"
        ))]
        if prime::os::core_shard::current_core().is_none() {
            return self.call_on_worker(handle, request).await;
        }
        SendPipe::call(&handle, request).await
    }

    /// Whether this client's upstream selected the tokio-compat wire via
    /// `"wire": "tokio"` in its spec. Absent ⟹ prime (the default). Only
    /// called from the `"tokio"`-gated dispatch arm (that arm needs the real
    /// `tokio` crate for `tokio::runtime::Handle`, which the bare
    /// `tokio-runtime` marker feature does not link) — so this must match
    /// that gate, not the narrower marker.
    #[cfg(feature = "tokio")]
    fn wire_is_tokio(&self) -> bool {
        self.inner.spec.get("wire").and_then(Value::as_str) == Some("tokio")
    }

    /// The runtime a tokio-wire dial hops onto when off a tokio reactor: the
    /// injected one if present, else (in a prime-default build) a process-shared
    /// tokio sidecar. `None` ⟹ no runtime available; dial inline.
    #[cfg(feature = "tokio")]
    fn tokio_hop_runtime(&self) -> Result<Option<Arc<dyn Runtime>>, ProximaError> {
        if let Some(injected) = self.inner.runtime.clone() {
            return Ok(Some(injected));
        }
        // a prime-default build with the tokio runtime impl gets a shared sidecar
        // for `"wire":"tokio"` upstreams; otherwise dial inline.
        #[cfg(all(feature = "runtime-prime", feature = "runtime-tokio"))]
        {
            return Ok(Some(shared_tokio_runtime()?));
        }
        #[cfg(not(all(feature = "runtime-prime", feature = "runtime-tokio")))]
        Ok(None)
    }

    /// run `Handler::call` on a prime worker and return the response. used by
    /// `send()` when the caller is NOT already on a worker (no CURRENT_REACTOR
    /// → proxima's TcpStream can't construct). dispatches onto the injected
    /// runtime, or a process-shared prime runtime the client owns, then awaits
    /// the result over a oneshot.
    ///
    /// mirrors `shared_prime_runtime`'s gate: its `None` arm calls that
    /// function unconditionally, so this must exist under the same conjunction.
    #[cfg(all(
        feature = "runtime-prime-executor",
        feature = "runtime-prime-inbox-alloc",
        feature = "runtime-prime-reactor",
        feature = "runtime-prime-bgpool"
    ))]
    pub(crate) async fn call_on_worker(
        &self,
        handle: PipeHandle,
        request: crate::request::Request<Bytes>,
    ) -> Result<crate::request::Response<Bytes>, ProximaError> {
        let runtime: Arc<dyn Runtime> = match self.inner.runtime.clone() {
            Some(runtime) => runtime,
            None => shared_prime_runtime()?,
        };
        Self::hop_onto(runtime, handle, request).await
    }

    /// Move `Handler::call` onto a runtime worker (`CoreId(0)`) and await the
    /// response over a oneshot — the shared hop both the prime off-worker path
    /// and the tokio-host path take. The runtime must host the reactor the
    /// transport needs (prime worker for a prime stream, tokio worker for a
    /// tokio stream); selecting that runtime is the caller's job.
    #[cfg(any(
        feature = "tokio-runtime",
        all(
            feature = "runtime-prime-executor",
            feature = "runtime-prime-inbox-alloc",
            feature = "runtime-prime-reactor",
            feature = "runtime-prime-bgpool"
        )
    ))]
    async fn hop_onto(
        runtime: Arc<dyn Runtime>,
        handle: PipeHandle,
        request: crate::request::Request<Bytes>,
    ) -> Result<crate::request::Response<Bytes>, ProximaError> {
        use crate::runtime::CoreId;
        let (sender, receiver) = futures::channel::oneshot::channel();
        let future = Box::pin(async move {
            let mut sender = sender;
            // the caller dropping its future drops the receiver; racing the
            // call against that cancellation drops the call future, which
            // closes the upstream socket instead of leaving it running detached.
            let outcome = {
                let call = std::pin::pin!(SendPipe::call(&handle, request));
                let cancelled =
                    std::pin::pin!(futures::future::poll_fn(|cx| sender.poll_canceled(cx)));
                match futures::future::select(call, cancelled).await {
                    futures::future::Either::Left((result, _)) => Some(result),
                    futures::future::Either::Right(_) => None,
                }
            };
            match outcome {
                Some(Ok(response)) => Self::hand_back_streamed(response, sender).await,
                Some(Err(error)) => {
                    let _ = sender.send(Err(error));
                }
                None => {}
            }
        });
        runtime
            .spawn_on_core(CoreId(0), future)
            .map_err(|err| ProximaError::Upstream(format!("client dispatch: {err}")))?;
        receiver
            .await
            .map_err(|_| ProximaError::Upstream("client dispatch cancelled".to_string()))?
    }

    /// Runs on the worker. A streamed response body holds the live socket the
    /// worker's reactor registered, and that socket only polls on the worker,
    /// so the body is pumped here and the caller's thread reads the chunks
    /// from a channel instead of the socket.
    #[cfg(any(
        feature = "tokio-runtime",
        all(
            feature = "runtime-prime-executor",
            feature = "runtime-prime-inbox-alloc",
            feature = "runtime-prime-reactor",
            feature = "runtime-prime-bgpool"
        )
    ))]
    async fn hand_back_streamed(
        mut response: crate::request::Response<Bytes>,
        sender: futures::channel::oneshot::Sender<
            Result<crate::request::Response<Bytes>, ProximaError>,
        >,
    ) {
        use futures::{SinkExt, StreamExt};

        let Some(stream) = response.stream.take() else {
            let _ = sender.send(Ok(response));
            return;
        };
        let trailers = stream.trailers_slot().cloned();
        let mut chunks = stream.into_chunk_stream();
        let (mut forward, relayed) = futures::channel::mpsc::channel(RELAY_CHUNKS_IN_FLIGHT);
        let mut relayed_stream = ResponseStream::new(relayed);
        if let Some(slot) = trailers {
            relayed_stream = relayed_stream.with_trailers_slot(slot);
        }
        response.stream = Some(relayed_stream);
        if sender.send(Ok(response)).is_err() {
            return;
        }
        while let Some(chunk) = chunks.next().await {
            let failed = chunk.is_err();
            if forward.send(chunk).await.is_err() || failed {
                break;
            }
        }
    }
}

/// how many body chunks the worker may run ahead of the calling thread; each
/// chunk is at most one socket read, so this bounds the relay at a few reads.
#[cfg(any(
    feature = "tokio-runtime",
    all(
        feature = "runtime-prime-executor",
        feature = "runtime-prime-inbox-alloc",
        feature = "runtime-prime-reactor",
        feature = "runtime-prime-bgpool"
    )
))]
const RELAY_CHUNKS_IN_FLIGHT: usize = 4;

/// `Client` is itself a [`Handler`](crate::pipe::Handler): composing it as a transport
/// stage routes the request through `Client::dispatch` (crate-private), so the
/// on/off-worker hop + self-owned runtime apply everywhere `Client` is used —
/// not just via the `call(..).send()` builder. This is the seam the OTLP exporter
/// (and any codec/middleware chain) composes so the wire send always goes through
/// the `proxima::Client` API rather than a hand-extracted transport handle.
impl SendPipe for Client {
    type In = crate::request::Request<Bytes>;
    type Out = crate::request::Response<Bytes>;
    type Err = ProximaError;

    fn call(
        &self,
        request: crate::request::Request<Bytes>,
    ) -> impl core::future::Future<Output = Result<crate::request::Response<Bytes>, ProximaError>> + Send
    {
        let client = self.clone();
        async move { client.dispatch(request).await }
    }
}

/// Fluent builder for [`Client`]: `Client::builder().http(url).tcp().build()`.
#[derive(Default)]
pub struct ClientBuilder {
    spec: serde_json::Map<String, Value>,
    /// the `http`/`https` url as the caller gave it, with the method's name for
    /// error text; held as bytes (no copy of a `&'static str` or a moved
    /// `String`) until `build()` checks and writes it once.
    http_url: Option<(&'static str, Bytes)>,
    /// the `proxy` url, held the same way until `build()`.
    proxy_url: Option<Bytes>,
    extra_factories: Vec<Arc<dyn PipeFactory>>,
    #[cfg(any(
        feature = "tokio-runtime",
        all(
            feature = "runtime-prime-executor",
            feature = "runtime-prime-inbox-alloc",
            feature = "runtime-prime-reactor",
            feature = "runtime-prime-bgpool"
        )
    ))]
    runtime: Option<Arc<dyn Runtime>>,
}

/// Check held url bytes as UTF-8 without copying; the error names the method.
fn url_str<'a>(method: &str, bytes: &'a Bytes) -> Result<&'a str, ProximaError> {
    core::str::from_utf8(bytes)
        .map_err(|err| ProximaError::Config(format!("`.{method}()` url is not valid UTF-8: {err}")))
}

/// A protocol defined outside this crate, plugged into `Client` (the
/// extensible half of the protocol surface). An impl supplies the spec it
/// lowers to AND the `PipeFactory` that resolves it — so a kafka/redis/private
/// crate adds a wire to `proxima::Client` with no edit here. Pair with a
/// per-crate extension trait (e.g. `FooClientExt::foo`) for fluent sugar.
///
/// # Write your own protocol
///
/// Every DSN-carrying method on
/// [`ClientProtocolExt`](crate::client::protocol::ClientProtocolExt)
/// (`.kafka()`, `.redis()`, `.pgwire()`, …) is built from exactly these two
/// pieces — a `ClientProtocol` impl plus a one-line extension trait. Nothing
/// about the mechanism is first-party-only; a downstream crate follows the
/// same three steps to teach `Client` a wire this workspace has never heard
/// of, without editing anything here.
///
/// ```
/// use std::future::Future;
/// use std::pin::Pin;
/// use std::sync::Arc;
///
/// use bytes::Bytes;
/// use serde_json::Value;
///
/// use proxima::{Client, ClientBuilder, ClientProtocol, ProximaError, Request, Response, SendPipe};
/// use proxima::pipe::{PipeHandle, into_handle};
/// use proxima::pipe_factory::PipeFactory;
///
/// // (1) The pipe your protocol dials to — a real implementation would open
/// // a socket here; this one answers in-process, standing in for the dial.
/// struct PingPipe;
///
/// impl SendPipe for PingPipe {
///     type In = Request<Bytes>;
///     type Out = Response<Bytes>;
///     type Err = ProximaError;
///     async fn call(&self, _request: Request<Bytes>) -> Result<Response<Bytes>, ProximaError> {
///         Ok(Response::ok("pong"))
///     }
/// }
///
/// // (2) The factory `ClientProtocol::factory` points at — resolves a spec
/// // into a live pipe, the same seam every first-party protocol factory
/// // (`proxima_kafka`'s, `proxima_redis`'s, …) implements.
/// struct PingPipeFactory;
///
/// impl PipeFactory for PingPipeFactory {
///     fn name(&self) -> &str {
///         "ping"
///     }
///
///     fn build(
///         &self,
///         _spec: &Value,
///         _inner: Option<PipeHandle>,
///     ) -> Pin<Box<dyn Future<Output = Result<PipeHandle, ProximaError>> + Send + '_>> {
///         Box::pin(async move { Ok(into_handle(PingPipe)) })
///     }
/// }
///
/// // (3) The `ClientProtocol` impl: what spec key selects this protocol,
/// // and which factory resolves it.
/// struct PingClientProtocol;
///
/// impl ClientProtocol for PingClientProtocol {
///     fn spec(&self) -> Value {
///         serde_json::json!({"type": "ping"})
///     }
///
///     fn factory(&self) -> Arc<dyn PipeFactory> {
///         Arc::new(PingPipeFactory)
///     }
/// }
///
/// // (4) The one-line extension trait — the same idiom every first-party
/// // `.kafka()`/`.redis()`/`.pgwire()` fluent method uses.
/// trait PingClientExt: Sized {
///     fn ping(self) -> Self;
/// }
///
/// impl PingClientExt for ClientBuilder {
///     fn ping(self) -> Self {
///         self.protocol(PingClientProtocol)
///     }
/// }
///
/// # #[proxima::main]
/// # async fn main() -> Result<(), ProximaError> {
/// // `use your_crate::PingClientExt;` is all a caller needs to unlock
/// // `.ping()` — it reads exactly like a first-party protocol method.
/// let client = Client::builder().ping().build()?;
/// let body = client.get("/").send().await?.text().await?;
/// assert_eq!(body, "pong");
/// # Ok(())
/// # }
/// ```
pub trait ClientProtocol {
    /// The spec this protocol lowers to (e.g. `{"type":"foo", ...}`); merged
    /// into the builder's spec.
    fn spec(&self) -> Value;
    /// The factory that resolves the spec's terminal, registered on top of the
    /// defaults for this client.
    fn factory(&self) -> Arc<dyn PipeFactory>;
    /// `true` when this crate's default registry already registers this
    /// protocol's factory (`load.rs` `default_pipe_factory_registry`), so
    /// [`ClientBuilder::protocol`] must not register it a second time. The
    /// registry refuses a duplicate name, so a protocol that returns `true` for a
    /// factory the defaults lack never resolves. Out-of-crate protocols keep the
    /// default `false`.
    fn is_default_registered(&self) -> bool {
        false
    }
}

impl ClientBuilder {
    // protocol axis (`.http()`/`.https()`/`.grpc()`/`.kafka()`/`.mqtt()`/
    // `.amqp()`/`.dns()`/`.memcached()`/`.redis()`/`.valkey()`/`.pgwire()`) is
    // `ClientProtocolExt`; transport axis (`.tcp()`/`.udp()`/`.quic()`/
    // `.proxy()`) is `ClientTransportExt`; security axis (`.tls()`) is
    // `ClientSecurityExt` — all TYPE-SPECIFIC extension traits (no blanket
    // impl) in the umbrella crate root, re-exported via `proxima::prelude`.
    // `use proxima::prelude::*;` (or the individual trait names) brings them
    // into scope — the method is on the page because you imported it. The
    // `.auth(ClientAuth)` escape hatch stays inherent.

    /// Hold the dial url as bytes for `build()` — the one door `.http()` and
    /// `.https()` share. `method` names the caller in a non-UTF-8 error.
    pub(crate) fn hold_http_url(mut self, method: &'static str, url: Bytes) -> Self {
        self.http_url = Some((method, url));
        self
    }

    /// Hold the egress proxy url as bytes for `build()`.
    pub(crate) fn hold_proxy_url(mut self, url: Bytes) -> Self {
        self.proxy_url = Some(url);
        self
    }

    /// Merge an arbitrary spec key (retry, synth, name, …) — same shape as a
    /// `[[pipe]]` entry. Lets the builder express anything `from_value` can.
    #[must_use]
    pub fn spec(mut self, key: impl Into<String>, value: Value) -> Self {
        self.spec.insert(key.into(), value);
        self
    }

    /// Configure trust roots for outbound HTTPS and gRPC-over-TLS requests.
    /// The destination hostname remains derived from each request URL; the
    /// config supplies the root source, custom CA bundle paths, and ALPN.
    #[cfg(feature = "http-prime-deps")]
    pub fn tls_client(
        mut self,
        config: proxima_tls::TlsClientConfig,
    ) -> Result<Self, ProximaError> {
        let value = serde_json::to_value(config).map_err(|error| {
            ProximaError::Config(format!("serialize outbound TLS client settings: {error}"))
        })?;
        self.spec.insert("tls_client".to_string(), value);
        Ok(self)
    }

    /// Plug in an out-of-crate protocol: merge its spec and register its
    /// factory. The typed, no-import path — `Client::builder().protocol(Foo::dsn(..))`.
    #[must_use]
    pub fn protocol(mut self, protocol: impl ClientProtocol) -> Self {
        if let Value::Object(map) = protocol.spec() {
            for (key, value) in map {
                self.spec.insert(key, value);
            }
        }
        if !protocol.is_default_registered() {
            self.extra_factories.push(protocol.factory());
        }
        self
    }

    /// Register a `PipeFactory` on top of the default set for this client — the
    /// escape hatch for a protocol/middleware factory this crate doesn't know.
    /// Pair with `.spec("type", json!("<name>"))` (or a fluent ext trait) to
    /// select it.
    #[must_use]
    pub fn factory(mut self, factory: Arc<dyn PipeFactory>) -> Self {
        self.extra_factories.push(factory);
        self
    }

    /// Inject the runtime `send()` dispatches onto when off-worker. Omit to let
    /// the client own a process-shared prime runtime (prime builds). On the tokio
    /// path, pass `TokioPerCoreRuntime::from_handle(host)` so a client called off
    /// the host runtime dials onto it instead of failing for want of a reactor.
    #[cfg(any(
        feature = "tokio-runtime",
        all(
            feature = "runtime-prime-executor",
            feature = "runtime-prime-inbox-alloc",
            feature = "runtime-prime-reactor",
            feature = "runtime-prime-bgpool"
        )
    ))]
    #[must_use]
    pub fn runtime(mut self, runtime: Arc<dyn Runtime>) -> Self {
        self.runtime = Some(runtime);
        self
    }

    /// Attach outbound authentication (the auth axis) — both first-class
    /// surfaces: `.auth(ClientAuth::bearer(t))` / `.auth(ClientAuth::basic(u,p))`
    /// or the fluent builder `.auth(OauthAuth::builder()…build())`. Lowers to a
    /// `client-auth` middleware wrapping the protocol terminal; the credential
    /// is injected per request by a pipe driving a `proxima-auth` FSM.
    #[must_use]
    pub fn auth(mut self, auth: impl Into<crate::settings::ClientAuth>) -> Self {
        let client_auth: crate::settings::ClientAuth = auth.into();
        let Spec::Inline(value) = client_auth.into() else {
            return self;
        };
        let entry = self
            .spec
            .entry("middleware".to_string())
            .or_insert_with(|| Value::Array(Vec::new()));
        if let Value::Array(array) = entry {
            array.push(value);
        }
        self
    }

    /// Static bearer token (the auth axis) — sugar for
    /// `.auth(ClientAuth::bearer(token))`. Lowers through the typed `ClientAuth`
    /// (the source of truth for the auth spec shape), so config and fluent agree.
    #[must_use]
    pub fn bearer_token(self, token: impl Into<String>) -> Self {
        self.auth(crate::settings::ClientAuth::bearer(token))
    }

    /// HTTP Basic credentials (the auth axis) — sugar for
    /// `.auth(ClientAuth::basic(user, password))`. Like `.bearer_token`, a static
    /// credential injected per request; the stateful schemes (oauth/scram) ride
    /// the same `.auth()` door but lower to an FSM-driven handshake pipe.
    #[must_use]
    pub fn login(self, user: impl Into<String>, password: impl Into<String>) -> Self {
        self.auth(crate::settings::ClientAuth::basic(user, password))
    }

    /// Build the immutable client.
    pub fn build(self) -> Result<Client, ProximaError> {
        let mut map = self.spec;
        if let Some((method, bytes)) = &self.http_url {
            map.insert("http".to_string(), Value::from(url_str(method, bytes)?));
        }
        if let Some(bytes) = &self.proxy_url {
            map.insert("proxy".to_string(), Value::from(url_str("proxy", bytes)?));
        }
        let spec = Value::Object(map);
        check_prime_http_spec(&spec)?;
        Ok(Client {
            inner: Arc::new(Inner {
                spec,
                handle: OnceCell::new(),
                injected: None,
                extra_factories: self.extra_factories,
                #[cfg(any(
                    feature = "tokio-runtime",
                    all(
                        feature = "runtime-prime-executor",
                        feature = "runtime-prime-inbox-alloc",
                        feature = "runtime-prime-reactor",
                        feature = "runtime-prime-bgpool"
                    )
                ))]
                runtime: self.runtime,
            }),
        })
    }
}

/// The base spec seam ([`proxima_config::sugar::SpecBuilder`]): the
/// TYPE-SPECIFIC axis extension traits (`ClientTransportExt` /
/// `ClientSecurityExt` / `ClientProtocolExt`, defined against `ClientBuilder`
/// directly — no blanket impl) call through this. `set` reuses the existing
/// `.spec()` so there is exactly one write path.
impl proxima_config::sugar::SpecBuilder for ClientBuilder {
    fn set(self, key: &str, value: impl Into<Value>) -> Self {
        self.spec(key, value.into())
    }

    fn push(mut self, key: &str, value: impl Into<Value>) -> Self {
        let entry = self
            .spec
            .entry(key.to_string())
            .or_insert_with(|| Value::Array(Vec::new()));
        if let Value::Array(array) = entry {
            array.push(value.into());
        }
        self
    }
}

/// Refuse a spec the prime h1 `http` factory would refuse, at the moment the
/// client is built rather than at its first request.
///
/// Applies only where `load` routes the spec to that factory: an `http` string
/// key, no `"transport": "quic"` (that goes to `h3-native`), and no
/// `"wire": "tokio"` while the `http-tokio` factory is registered. It calls the
/// factory's own parsers (`parse_h1_upstream_url`, `parse_proxy`), so the
/// builder and the factory cannot disagree and the error text is the factory's.
/// Compiled only under the cfg that registers the prime `http` factory (see
/// `load.rs`); other builds have no such factory and accept the spec here,
/// leaving the check to whichever backend serves it. A caller factory cannot
/// shadow `http`: the registry refuses a duplicate name (`AlreadyRegistered`,
/// `proxima-core/src/factory.rs`), so in a prime build this parser is the only one.
#[cfg(all(
    any(unix, windows),
    feature = "http-prime-deps",
    feature = "runtime-prime"
))]
fn check_prime_http_spec(spec: &Value) -> Result<(), ProximaError> {
    let Some(url) = spec.get("http").and_then(Value::as_str) else {
        return Ok(());
    };
    let transport = spec.get("transport").and_then(Value::as_str);
    let tokio_wire =
        cfg!(feature = "http-hyper") && spec.get("wire").and_then(Value::as_str) == Some("tokio");
    if transport == Some("quic") || tokio_wire {
        return Ok(());
    }
    parse_h1_upstream_url(url, transport)?;
    spec.get("proxy")
        .and_then(Value::as_str)
        .map(parse_proxy)
        .transpose()?;
    Ok(())
}

#[cfg(not(all(
    any(unix, windows),
    feature = "http-prime-deps",
    feature = "runtime-prime"
)))]
fn check_prime_http_spec(_spec: &Value) -> Result<(), ProximaError> {
    Ok(())
}

/// the process-shared prime runtime for off-worker client calls. one 1-core
/// runtime, leaked, reused by every runtime-less client — the same pattern the
/// `#[proxima::test]` harness uses for its client dispatch.
///
/// `prime::os::runtime::PrimeRuntime` (the type this builds) has its own
/// module-level gate requiring executor + inbox-alloc + reactor + bgpool
/// together; the bare `runtime-prime` feature doesn't guarantee any of those.
#[cfg(all(
    feature = "runtime-prime-executor",
    feature = "runtime-prime-inbox-alloc",
    feature = "runtime-prime-reactor",
    feature = "runtime-prime-bgpool"
))]
fn shared_prime_runtime() -> Result<Arc<dyn Runtime>, ProximaError> {
    use std::sync::OnceLock;

    use prime::os::runtime::PrimeRuntime;

    static SHARED: OnceLock<Arc<PrimeRuntime>> = OnceLock::new();
    if let Some(existing) = SHARED.get() {
        let runtime: Arc<dyn Runtime> = existing.clone();
        return Ok(runtime);
    }
    let built = Arc::new(PrimeRuntime::new(1).map_err(|err| {
        ProximaError::Upstream(format!("build shared prime client runtime: {err}"))
    })?);
    // a concurrent caller may have won the race; keep whichever landed first.
    let runtime: Arc<dyn Runtime> = SHARED.get_or_init(|| built).clone();
    Ok(runtime)
}

/// a process-shared tokio sidecar for `"wire":"tokio"` upstreams dialed from a
/// prime-default process — one 1-core `TokioPerCoreRuntime`, leaked and reused,
/// so a prime worker can dial a tokio-only upstream without the caller owning a
/// tokio runtime. the compatibility shim for systems that stay on tokio.
/// only reachable through `tokio_hop_runtime`, which itself requires the full
/// `tokio` feature — this gate must include it too, or it goes dead whenever
/// `runtime-prime` + `runtime-tokio` are on without `tokio`.
#[cfg(all(
    feature = "tokio",
    feature = "runtime-prime",
    feature = "runtime-tokio"
))]
fn shared_tokio_runtime() -> Result<Arc<dyn Runtime>, ProximaError> {
    use std::sync::OnceLock;

    use crate::runtime::TokioPerCoreRuntime;

    static SHARED: OnceLock<Arc<TokioPerCoreRuntime>> = OnceLock::new();
    if let Some(existing) = SHARED.get() {
        let runtime: Arc<dyn Runtime> = existing.clone();
        return Ok(runtime);
    }
    let built = Arc::new(TokioPerCoreRuntime::new(1).map_err(|err| {
        ProximaError::Upstream(format!("build shared tokio client sidecar: {err}"))
    })?);
    let runtime: Arc<dyn Runtime> = SHARED.get_or_init(|| built).clone();
    Ok(runtime)
}

fn toml_to_json(value: toml::Value) -> Value {
    match value {
        toml::Value::String(text) => Value::String(text),
        toml::Value::Integer(number) => Value::Number(number.into()),
        toml::Value::Float(number) => serde_json::Number::from_f64(number)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        toml::Value::Boolean(flag) => Value::Bool(flag),
        toml::Value::Datetime(timestamp) => Value::String(timestamp.to_string()),
        toml::Value::Array(items) => Value::Array(items.into_iter().map(toml_to_json).collect()),
        toml::Value::Table(table) => Value::Object(
            table
                .into_iter()
                .map(|(key, value)| (key, toml_to_json(value)))
                .collect(),
        ),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::client::protocol::ClientProtocolExt;
    use crate::client::security::ClientSecurityExt;
    use crate::client::transport::ClientTransportExt;
    use serde_json::json;

    /// A protocol defined "outside" this crate: a factory the default registry
    /// has never heard of, returning a Handler that does no I/O. Proves the
    /// extensibility seam — `.factory()` + `{"type":"mock"}` reaches it through
    /// the same `Client`, no edit to `load.rs`.
    #[allow(dead_code)]
    struct MockFactory;

    impl crate::pipe_factory::PipeFactory for MockFactory {
        fn name(&self) -> &str {
            "mock"
        }

        fn build(
            &self,
            _spec: &Value,
            _inner: Option<PipeHandle>,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<PipeHandle, ProximaError>> + Send + '_>,
        > {
            Box::pin(async move { Ok(crate::pipe::into_handle(MockPipe)) })
        }
    }

    #[allow(dead_code)]
    struct MockPipe;

    impl SendPipe for MockPipe {
        type In = crate::request::Request<Bytes>;
        type Out = crate::request::Response<Bytes>;
        type Err = ProximaError;

        fn call(
            &self,
            _request: crate::request::Request<Bytes>,
        ) -> impl std::future::Future<
            Output = Result<crate::request::Response<Bytes>, ProximaError>,
        > + Send {
            async move { Ok(crate::request::Response::ok("mock-protocol-reply")) }
        }
    }

    #[cfg(feature = "runtime-prime")]
    #[test]
    fn external_factory_registered_via_builder_is_reachable() {
        // a factory the crate does not know, plugged in at the builder and
        // selected by `{"type":"mock"}` — the "extensible" half of the surface.
        let body = futures::executor::block_on(async {
            let client = Client::builder()
                .factory(Arc::new(MockFactory))
                .spec("type", json!("mock"))
                .build()
                .expect("build");
            let response = client.call("GET", "/").send().await.expect("send");
            response.text().await.expect("text")
        });
        assert_eq!(body, "mock-protocol-reply");
    }

    /// A `ClientProtocol` defined "outside" this crate — the typed sibling of
    /// `external_factory_registered_via_builder_is_reachable` above: instead
    /// of a caller hand-writing `.factory(..).spec("type", ..)` itself, one
    /// `.protocol(MockClientProtocol)` call merges the spec AND registers the
    /// factory in one step. Reuses `MockFactory`/`MockPipe` — the seam under
    /// test is `.protocol()`, not the factory it carries.
    #[allow(dead_code)]
    struct MockClientProtocol;

    impl ClientProtocol for MockClientProtocol {
        fn spec(&self) -> Value {
            json!({"type": "mock"})
        }

        fn factory(&self) -> Arc<dyn PipeFactory> {
            Arc::new(MockFactory)
        }
    }

    #[cfg(feature = "runtime-prime")]
    #[test]
    fn external_protocol_registered_via_dot_protocol_is_reachable() {
        let body = futures::executor::block_on(async {
            let client = Client::builder()
                .protocol(MockClientProtocol)
                .build()
                .expect("build");
            let response = client.call("GET", "/").send().await.expect("send");
            response.text().await.expect("text")
        });
        assert_eq!(body, "mock-protocol-reply");
    }

    fn is_already_registered(error: &ProximaError) -> bool {
        matches!(
            error,
            ProximaError::RegistryKind(proxima_core::RegistryError::AlreadyRegistered { .. })
        )
    }

    #[cfg(all(
        feature = "pgwire-client",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    #[test]
    fn pgwire_sugar_builds_handle_without_registering_the_factory_twice() {
        let result = futures::executor::block_on(async {
            let client = Client::builder()
                .pgwire("postgres://u:p@127.0.0.1:1/db")
                .build()
                .expect("build");
            client.handle().await.map(|_| ())
        });
        if let Err(error) = result {
            assert!(
                !is_already_registered(&error),
                "double registration: {error}"
            );
        }
    }

    #[cfg(all(
        feature = "redis-client",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    #[test]
    fn redis_sugar_builds_handle_without_registering_the_factory_twice() {
        let result = futures::executor::block_on(async {
            let client = Client::builder()
                .redis("redis://127.0.0.1:1")
                .build()
                .expect("build");
            client.handle().await.map(|_| ())
        });
        if let Err(error) = result {
            assert!(
                !is_already_registered(&error),
                "double registration: {error}"
            );
        }
    }

    struct CollidingFactory;

    impl crate::pipe_factory::PipeFactory for CollidingFactory {
        fn name(&self) -> &str {
            "pgwire"
        }

        fn build(
            &self,
            _spec: &Value,
            _inner: Option<PipeHandle>,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<PipeHandle, ProximaError>> + Send + '_>,
        > {
            Box::pin(async move { Ok(crate::pipe::into_handle(MockPipe)) })
        }
    }

    #[cfg(all(
        feature = "pgwire-client",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    #[test]
    fn foreign_factory_colliding_with_a_default_name_is_refused() {
        let error = futures::executor::block_on(async {
            let client = Client::builder()
                .factory(Arc::new(CollidingFactory))
                .spec("type", json!("pgwire"))
                .build()
                .expect("build");
            client.handle().await.map(|_| ())
        })
        .expect_err("a foreign factory must not shadow a default");
        assert!(is_already_registered(&error), "wrong error: {error}");
    }
    #[test]
    fn from_pipe_dispatches_to_an_in_process_pipe_with_no_spec() {
        // the in-process seam: a client built straight from a mounted pipe routes
        // every request to it, loading no spec and binding no socket — the shape a
        // test or embedding uses to drive a mounted App/fake with the real client.
        let body = futures::executor::block_on(async {
            let client = Client::from_pipe(MockPipe);
            let response = client.call("GET", "/").send().await.expect("send");
            response.text().await.expect("text")
        });
        assert_eq!(body, "mock-protocol-reply");
    }

    /// the self-contained client: a plain `#[test]` runs OFF a prime worker
    /// (no CURRENT_REACTOR, no tokio), yet `send()` succeeds — it auto-dispatches
    /// onto the shared prime runtime. this is the path that lets reqwest leave:
    /// any caller, any thread, can use `proxima::Client`. server + drive are
    /// std + `futures::executor::block_on` — zero tokio.
    // mirrors `shared_prime_runtime`'s gate: the bare `runtime-prime` flag
    // doesn't guarantee executor + inbox-alloc + reactor + bgpool are all
    // present, and this test exercises exactly that off-worker dispatch path.
    #[cfg(all(
        feature = "http-prime",
        feature = "runtime-prime-executor",
        feature = "runtime-prime-inbox-alloc",
        feature = "runtime-prime-reactor",
        feature = "runtime-prime-bgpool"
    ))]
    #[test]
    fn client_send_auto_dispatches_when_off_worker() {
        use std::io::{Read as _, Write as _};
        use std::net::{Ipv4Addr, SocketAddr, TcpListener};
        use std::sync::mpsc;

        let (port_tx, port_rx) = mpsc::channel();
        let server = std::thread::spawn(move || {
            let listener =
                TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))).expect("bind");
            port_tx
                .send(listener.local_addr().expect("addr").port())
                .expect("send port");
            let (mut socket, _) = listener.accept().expect("accept");
            let mut buffer = Vec::new();
            let mut scratch = [0_u8; 1024];
            loop {
                let read = socket.read(&mut scratch).expect("read");
                buffer.extend_from_slice(&scratch[..read]);
                if buffer.windows(4).any(|window| window == b"\r\n\r\n") {
                    break;
                }
            }
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello")
                .expect("write");
            socket.flush().expect("flush");
        });
        let port = port_rx.recv().expect("port");

        // this libtest thread is NOT a prime worker. drive the async send with
        // futures' executor (not tokio); send() auto-dispatches to the runtime.
        let body = futures::executor::block_on(async {
            let client = Client::from_value(json!({ "http": format!("http://127.0.0.1:{port}") }))
                .expect("build");
            let response = client
                .call("GET", "/path")
                .send()
                .await
                .expect("send off-worker");
            assert_eq!(response.status(), 200);
            response.bytes().await.expect("bytes")
        });
        assert_eq!(&body[..], b"hello");
        server.join().expect("server join");
    }

    /// regression: the response body of an off-worker `send()` is read on the
    /// caller's thread, but the live socket it streams from is registered with
    /// the prime worker's reactor. a body larger than the 16 KiB head scratch
    /// leaves bytes on the socket, so `bytes()` polled off the worker failed
    /// with `registered socket used off its owning prime worker`. `hop_onto`
    /// now pumps the body on the worker and relays chunks over a channel.
    /// repeated because the failure raced the worker's read.
    #[cfg(all(
        feature = "http-prime",
        feature = "runtime-prime-executor",
        feature = "runtime-prime-inbox-alloc",
        feature = "runtime-prime-reactor",
        feature = "runtime-prime-bgpool"
    ))]
    #[test]
    fn off_worker_send_reads_body_larger_than_head_scratch() {
        use std::io::{Read as _, Write as _};
        use std::net::{Ipv4Addr, SocketAddr, TcpListener};
        use std::sync::mpsc;

        const ATTEMPTS: usize = 30;
        const BODY_LEN: usize = 88 * 1024;
        let expected: Vec<u8> = (0..BODY_LEN)
            .map(|index| u8::try_from(index * 31 % 251).expect("fits in a byte"))
            .collect();

        let mut failures = Vec::new();
        for attempt in 0..ATTEMPTS {
            let (port_tx, port_rx) = mpsc::channel();
            let body = expected.clone();
            let server = std::thread::spawn(move || {
                let listener =
                    TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))).expect("bind");
                port_tx
                    .send(listener.local_addr().expect("addr").port())
                    .expect("send port");
                let (mut socket, _) = listener.accept().expect("accept");
                let mut buffer = Vec::new();
                let mut scratch = [0_u8; 1024];
                loop {
                    let read = socket.read(&mut scratch).expect("read");
                    buffer.extend_from_slice(&scratch[..read]);
                    if read == 0 || buffer.windows(4).any(|window| window == b"\r\n\r\n") {
                        break;
                    }
                }
                let mut response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                    body.len()
                )
                .into_bytes();
                response.extend_from_slice(&body);
                socket.write_all(&response).expect("write");
                socket.flush().expect("flush");
            });
            let port = port_rx.recv().expect("port");

            // this libtest thread is not a prime worker; the body is polled here.
            let outcome = futures::executor::block_on(async {
                let client =
                    Client::from_value(json!({ "http": format!("http://127.0.0.1:{port}") }))
                        .expect("build");
                let response = client
                    .call("GET", "/v1/chat/completions")
                    .send()
                    .await
                    .map_err(|error| format!("send: {error}"))?;
                response
                    .bytes()
                    .await
                    .map_err(|error| format!("bytes: {error}"))
            });
            match outcome {
                Ok(received) if received[..] == expected[..] => {}
                Ok(received) => failures.push(format!(
                    "attempt {attempt}: body differs ({} of {} bytes)",
                    received.len(),
                    expected.len()
                )),
                Err(error) => failures.push(format!("attempt {attempt}: {error}")),
            }
            server.join().expect("server join");
        }
        assert!(
            failures.is_empty(),
            "{} of {ATTEMPTS} off-worker body reads failed: {failures:?}",
            failures.len()
        );
    }

    /// drives one POST whose upstream reads the request and never answers,
    /// drops the caller's `send()` future (a caller's timeout) while the
    /// client stays alive, and returns what the upstream saw on its socket.
    /// the client must outlive the cancel: dropping it closes its pool, which
    /// would mask a connection the pool kept.
    #[cfg(all(
        feature = "http-prime",
        feature = "runtime-prime-executor",
        feature = "runtime-prime-inbox-alloc",
        feature = "runtime-prime-reactor",
        feature = "runtime-prime-bgpool"
    ))]
    fn dropped_send_observed_by_upstream(
        spec_for: impl FnOnce(u16) -> serde_json::Value,
    ) -> String {
        use std::io::{ErrorKind, Read as _};
        use std::net::{Ipv4Addr, SocketAddr, TcpListener};
        use std::sync::mpsc;
        use std::time::Duration;

        const CLOSE_BOUND: Duration = Duration::from_secs(10);
        let (port_tx, port_rx) = mpsc::channel();
        let (request_read_tx, request_read_rx) = mpsc::channel();
        let (observed_tx, observed_rx) = mpsc::channel();
        let server = std::thread::spawn(move || {
            let listener =
                TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))).expect("bind");
            port_tx
                .send(listener.local_addr().expect("addr").port())
                .expect("send port");
            let (mut socket, _) = listener.accept().expect("accept");
            socket
                .set_read_timeout(Some(CLOSE_BOUND))
                .expect("read timeout");
            let mut buffer = Vec::new();
            let mut scratch = [0_u8; 1024];
            while !buffer.windows(4).any(|window| window == b"\r\n\r\n") {
                let read = socket.read(&mut scratch).expect("read request");
                assert!(read > 0, "client closed before sending a full request");
                buffer.extend_from_slice(&scratch[..read]);
            }
            request_read_tx.send(()).expect("signal request read");
            let observed = match socket.read(&mut scratch) {
                Ok(0) => "eof".to_string(),
                Ok(read) => format!("unexpected {read} bytes"),
                Err(error)
                    if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) =>
                {
                    format!("still open after {CLOSE_BOUND:?}")
                }
                Err(error) => format!("reset: {error}"),
            };
            observed_tx.send(observed).expect("send observed");
        });
        let port = port_rx.recv().expect("port");

        let (cancel_tx, cancel_rx) = futures::channel::oneshot::channel::<()>();
        let canceller = std::thread::spawn(move || {
            request_read_rx.recv().expect("request read signal");
            cancel_tx.send(()).expect("cancel");
        });

        // the caller's thread is not a prime worker; select drops the send future
        // when the cancel signal fires, as a caller's timeout would.
        let client = Client::from_value(spec_for(port)).expect("build");
        let cancelled = futures::executor::block_on(async {
            let request = client
                .call("POST", "/v1/chat/completions")
                .header("authorization", "Bearer sk-test")
                .json(&json!({ "model": "gpt-4o", "messages": [{ "role": "user", "content": "summarize notes.txt" }] }))
                .expect("json body");
            let send = std::pin::pin!(request.send());
            matches!(
                futures::future::select(send, cancel_rx).await,
                futures::future::Either::Right(_)
            )
        });
        assert!(cancelled, "send finished before the caller cancelled it");

        let observed = observed_rx
            .recv_timeout(CLOSE_BOUND + Duration::from_secs(5))
            .expect("server observed the socket state");
        canceller.join().expect("canceller join");
        server.join().expect("server join");
        drop(client);
        observed
    }

    /// regression: dropping the outer `send()` future (a caller's timeout) left
    /// the request running detached on the prime worker, then (after `hop_onto`
    /// raced the call against the caller's cancellation) left its connection
    /// in the h1 pool slot with the response unread. the socket must close
    /// while the client that opened it is still alive.
    #[cfg(all(
        feature = "http-prime",
        feature = "runtime-prime-executor",
        feature = "runtime-prime-inbox-alloc",
        feature = "runtime-prime-reactor",
        feature = "runtime-prime-bgpool"
    ))]
    #[test]
    fn off_worker_send_dropped_by_caller_closes_the_upstream_socket() {
        let observed = dropped_send_observed_by_upstream(
            |port| json!({ "http": format!("http://127.0.0.1:{port}") }),
        );
        assert_eq!(observed, "eof", "upstream socket after caller dropped send");
    }

    /// the same cancellation through the spec ragd's llm provider builds:
    /// a retry middleware sits between `dispatch` and the socket.
    #[cfg(all(
        feature = "http-prime",
        feature = "runtime-prime-executor",
        feature = "runtime-prime-inbox-alloc",
        feature = "runtime-prime-reactor",
        feature = "runtime-prime-bgpool"
    ))]
    #[test]
    fn off_worker_send_dropped_by_caller_closes_the_socket_through_retry() {
        let observed = dropped_send_observed_by_upstream(|port| {
            json!({
                "name": "ragd-llm",
                "http": format!("http://127.0.0.1:{port}"),
                "retry": {
                    "max_attempts": 5,
                    "base_delay_ms": 500,
                    "max_delay_ms": 30_000,
                    "retry_on_status": [408, 429, 500, 502, 503, 504],
                    "retry_on_error": true,
                },
            })
        });
        assert_eq!(
            observed, "eof",
            "upstream socket after caller dropped send through retry"
        );
    }

    /// Live oauth (#3) end-to-end through `proxima::Client` against real loopback
    /// servers: the `.auth(OauthAuth::builder()…)` builder lowers to a client-auth
    /// middleware, whose oauth pipe fetches a token from a real HTTP token
    /// endpoint, then injects `Bearer <token>` on the real HTTP backend call. No
    /// mocks — both sub-pipes are the prime HTTP client. Proves config/fluent →
    /// middleware → pipe → FSM → exchange-sub-pipe → inject, end to end.
    // mirrors `shared_prime_runtime`'s gate: the bare `runtime-prime` flag
    // doesn't guarantee executor + inbox-alloc + reactor + bgpool are all
    // present, and this test exercises exactly that off-worker dispatch path.
    #[cfg(all(
        feature = "http-prime",
        feature = "runtime-prime-executor",
        feature = "runtime-prime-inbox-alloc",
        feature = "runtime-prime-reactor",
        feature = "runtime-prime-bgpool"
    ))]
    #[test]
    fn oauth_client_fetches_token_and_injects_bearer_against_real_servers() {
        use std::io::{Read as _, Write as _};
        use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
        use std::sync::mpsc;
        use std::sync::{Arc, Mutex};

        use crate::settings::OauthAuth;

        fn read_head(socket: &mut TcpStream) -> Vec<u8> {
            let mut buffer = Vec::new();
            let mut scratch = [0_u8; 1024];
            loop {
                let read = socket.read(&mut scratch).expect("read");
                buffer.extend_from_slice(&scratch[..read]);
                if read == 0 || buffer.windows(4).any(|window| window == b"\r\n\r\n") {
                    break;
                }
            }
            buffer
        }

        // token endpoint: any POST -> a client-credentials token response.
        let (token_tx, token_rx) = mpsc::channel();
        let token_server = std::thread::spawn(move || {
            let listener =
                TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))).expect("bind token");
            token_tx
                .send(listener.local_addr().expect("addr").port())
                .expect("send token port");
            let (mut socket, _) = listener.accept().expect("accept token");
            let _ = read_head(&mut socket);
            let body = b"{\"access_token\":\"at-xyz\",\"expires_in\":3600}";
            socket
                .write_all(
                    format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len()).as_bytes(),
                )
                .expect("write token head");
            socket.write_all(body).expect("write token body");
            socket.flush().expect("flush token");
        });
        let token_port = token_rx.recv().expect("token port");

        // backend: captures the Authorization header the oauth pipe injected.
        let (backend_tx, backend_rx) = mpsc::channel();
        let auth_seen: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let auth_for_server = auth_seen.clone();
        let backend_server = std::thread::spawn(move || {
            let listener = TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
                .expect("bind backend");
            backend_tx
                .send(listener.local_addr().expect("addr").port())
                .expect("send backend port");
            let (mut socket, _) = listener.accept().expect("accept backend");
            let head = read_head(&mut socket);
            let text = String::from_utf8_lossy(&head);
            let authorization = text
                .lines()
                .find(|line| line.to_ascii_lowercase().starts_with("authorization:"))
                .map(|line| line["authorization:".len()..].trim().to_string());
            *auth_for_server.lock().expect("auth lock") = authorization;
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .expect("write backend");
            socket.flush().expect("flush backend");
        });
        let backend_port = backend_rx.recv().expect("backend port");

        let body = futures::executor::block_on(async {
            let client = Client::builder()
                .http(format!("http://127.0.0.1:{backend_port}"))
                .auth(
                    OauthAuth::builder()
                        .token_url(format!("http://127.0.0.1:{token_port}"))
                        .client_id("id")
                        .client_secret("secret")
                        .build(),
                )
                .build()
                .expect("build");
            let response = client.call("GET", "/").send().await.expect("send");
            assert_eq!(response.status(), 200);
            response.bytes().await.expect("bytes")
        });
        assert_eq!(&body[..], b"ok");
        assert_eq!(
            auth_seen.lock().expect("auth lock").as_deref(),
            Some("Bearer at-xyz")
        );
        token_server.join().expect("token join");
        backend_server.join().expect("backend join");
    }

    #[proxima::test]
    async fn from_value_with_http_spec_builds_lazy_handle_on_first_use() {
        let client = Client::from_value(json!({
            "synth": { "status": 200, "body": "hi" },
        }))
        .expect("build");
        assert!(client.inner.handle.get().is_none());
        let _handle = client.handle().await.expect("handle");
        assert!(client.inner.handle.get().is_some());
    }

    #[proxima::test]
    async fn call_returns_request_builder_for_method_path() {
        let client = Client::from_value(json!({
            "synth": { "status": 200, "body": "hi" },
        }))
        .expect("build");
        let request = client.call("GET", "/foo");
        assert_eq!(request.method(), "GET");
        assert_eq!(request.path(), b"/foo");
    }

    #[test]
    fn verbs_map_to_methods_and_builder_lowers_axes() {
        let client =
            Client::from_value(json!({ "synth": { "status": 200, "body": "ok" } })).expect("build");
        assert_eq!(client.post("/x").method(), "POST");
        assert_eq!(client.get("/y").method(), "GET");
        assert_eq!(client.delete("/z").method(), "DELETE");
        assert_eq!(client.put("/p").method(), "PUT");
        assert_eq!(client.patch("/q").method(), "PATCH");
        assert_eq!(client.head("/h").method(), "HEAD");

        // protocol × transport × proxy lower to the spec keys the registry resolves.
        let built = Client::builder()
            .https("https://api.example.com")
            .tls()
            .proxy("http://127.0.0.1:8080")
            .build()
            .expect("builder build");
        assert_eq!(
            built.inner.spec.get("http").and_then(Value::as_str),
            Some("https://api.example.com")
        );
        assert_eq!(
            built.inner.spec.get("transport").and_then(Value::as_str),
            Some("tls")
        );
        assert_eq!(
            built.inner.spec.get("proxy").and_then(Value::as_str),
            Some("http://127.0.0.1:8080")
        );

        // the headline parity: the fluent builder and the config file lower to
        // the IDENTICAL spec (one door). `.tls()` is the `ClientSecurityExt` twin of
        // `transport = "tls"`; both Clients carry the same `inner.spec`.
        let fluent = Client::builder()
            .http("https://api.example.com")
            .tls()
            .proxy("http://127.0.0.1:8080")
            .build()
            .expect("fluent build");
        let config = Client::from_value(json!({
            "http": "https://api.example.com",
            "transport": "tls",
            "proxy": "http://127.0.0.1:8080",
        }))
        .expect("config build");
        assert_eq!(fluent.inner.spec, config.inner.spec);

        // grpc protocol lowers to the `grpc` key (transport factory pending).
        let grpc = Client::builder()
            .grpc("https://collector:4317")
            .build()
            .expect("grpc build");
        assert_eq!(
            grpc.inner.spec.get("grpc").and_then(Value::as_str),
            Some("https://collector:4317")
        );
    }

    #[cfg(feature = "http-prime-deps")]
    #[test]
    fn tls_client_settings_are_carried_by_the_universal_client_spec() {
        let config = proxima_tls::TlsClientConfig::layered()
            .with_root_source(proxima_tls::RootSource::Native)
            .with_ca_bundle_paths(vec!["corp.pem".into()])
            .build_for_client()
            .expect("TLS client config");
        let built = Client::builder()
            .https("https://api.example.com")
            .tls_client(config)
            .expect("attach TLS client config")
            .build()
            .expect("client build");
        assert_eq!(built.inner.spec["tls_client"]["root_source"], "native");
        assert_eq!(
            built.inner.spec["tls_client"]["ca_bundle_paths"][0],
            "corp.pem"
        );

        let configured = Client::from_value(serde_json::json!({
            "http": "https://api.example.com",
            "tls_client": {
                "root_source": "custom_only",
                "ca_bundle_paths": ["private-root.pem"]
            }
        }))
        .expect("client config file shape");
        assert_eq!(
            configured.inner.spec["tls_client"]["root_source"],
            "custom_only"
        );
    }

    #[test]
    fn tcp_udp_quic_write_the_transport_key() {
        let tcp = Client::builder().tcp().build().expect("tcp build");
        assert_eq!(
            tcp.inner.spec.get("transport").and_then(Value::as_str),
            Some("tcp")
        );
        let udp = Client::builder().udp().build().expect("udp build");
        assert_eq!(
            udp.inner.spec.get("transport").and_then(Value::as_str),
            Some("udp")
        );
        let quic = Client::builder().quic().build().expect("quic build");
        assert_eq!(
            quic.inner.spec.get("transport").and_then(Value::as_str),
            Some("quic")
        );
    }

    #[test]
    fn auth_lowers_both_surfaces_to_a_client_auth_middleware() {
        use crate::settings::{ClientAuth, OauthAuth};

        // surface 1 — the constructor sugar
        let bearer = Client::builder()
            .http("http://x")
            .auth(ClientAuth::bearer("tok"))
            .build()
            .expect("build");
        let mw = bearer
            .inner
            .spec
            .get("middleware")
            .and_then(Value::as_array)
            .expect("middleware");
        assert_eq!(mw.len(), 1);
        assert_eq!(
            mw[0].get("type").and_then(Value::as_str),
            Some("client-auth")
        );
        assert_eq!(mw[0].get("scheme").and_then(Value::as_str), Some("bearer"));
        assert_eq!(mw[0].get("token").and_then(Value::as_str), Some("tok"));

        // the `.bearer_token()` axis sugar must lower to the IDENTICAL spec as
        // the explicit `.auth(ClientAuth::bearer(..))` — same source of truth.
        let sugar = Client::builder()
            .http("http://x")
            .bearer_token("tok")
            .build()
            .expect("build");
        assert_eq!(sugar.inner.spec, bearer.inner.spec);

        // `.login()` is the Basic-credential axis sugar (ClientAuth::basic).
        let login = Client::builder()
            .http("http://x")
            .login("u", "p")
            .build()
            .expect("build");
        let lmw = login
            .inner
            .spec
            .get("middleware")
            .and_then(Value::as_array)
            .expect("middleware");
        assert_eq!(lmw[0].get("scheme").and_then(Value::as_str), Some("basic"));
        assert_eq!(lmw[0].get("username").and_then(Value::as_str), Some("u"));
        assert_eq!(lmw[0].get("password").and_then(Value::as_str), Some("p"));

        // surface 2 — the fluent builder (OauthAuth -> ClientAuth via Into)
        let oauth = Client::builder()
            .http("http://x")
            .auth(
                OauthAuth::builder()
                    .token_url("https://idp/token")
                    .client_id("id")
                    .client_secret("secret")
                    .build(),
            )
            .build()
            .expect("build");
        let mw = oauth
            .inner
            .spec
            .get("middleware")
            .and_then(Value::as_array)
            .expect("middleware");
        assert_eq!(mw[0].get("scheme").and_then(Value::as_str), Some("oauth"));
        assert_eq!(
            mw[0].get("token_url").and_then(Value::as_str),
            Some("https://idp/token")
        );

        // the new auth variants ride the SAME `.auth()` door (SigV4Auth /
        // DigestAuth -> ClientAuth via Into) — both surfaces, one source.
        use crate::settings::{DigestAuth, SigV4Auth};
        let sigv4 = Client::builder()
            .http("http://x")
            .auth(
                SigV4Auth::builder()
                    .access_key_id("AKID")
                    .secret_access_key("sk")
                    .region("us-east-1")
                    .service("s3")
                    .build(),
            )
            .build()
            .expect("build");
        let smw = sigv4
            .inner
            .spec
            .get("middleware")
            .and_then(Value::as_array)
            .expect("middleware");
        assert_eq!(smw[0].get("scheme").and_then(Value::as_str), Some("sigv4"));
        assert_eq!(
            smw[0].get("region").and_then(Value::as_str),
            Some("us-east-1")
        );
        assert_eq!(smw[0].get("service").and_then(Value::as_str), Some("s3"));

        let digest = Client::builder()
            .http("http://x")
            .auth(
                DigestAuth::builder()
                    .username("Mufasa")
                    .password("Circle of Life")
                    .build(),
            )
            .build()
            .expect("build");
        let dmw = digest
            .inner
            .spec
            .get("middleware")
            .and_then(Value::as_array)
            .expect("middleware");
        assert_eq!(dmw[0].get("scheme").and_then(Value::as_str), Some("digest"));
        assert_eq!(
            dmw[0].get("username").and_then(Value::as_str),
            Some("Mufasa")
        );
    }

    /// The existing `Client` requests-style API, driven on the prime
    /// backend: a loopback h1 server (tokio + std thread) and the
    /// `Client` resolved through the prime `PrimeHttpPipeFactory`
    /// (registered for `"http"` under `http-prime`). Proves the same
    /// `Client::from_value` / `.call().send()` surface dispatches over
    /// the prime stack — no `HttpClient`, no new client type.
    #[cfg(all(feature = "http-prime", feature = "runtime-prime", feature = "tokio"))]
    #[test]
    fn client_get_roundtrip_over_prime_backend() {
        use std::net::{Ipv4Addr, SocketAddr};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};
        use std::time::{Duration, Instant};

        use crate::CoreId;
        use prime::os::core_shard;

        let port_slot: Arc<Mutex<Option<u16>>> = Arc::new(Mutex::new(None));
        let port_for_server = port_slot.clone();
        let server_ready = Arc::new(AtomicBool::new(false));
        let server_ready_clone = server_ready.clone();

        let server_thread = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("server runtime");
            runtime.block_on(async move {
                use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
                let listener =
                    tokio::net::TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
                        .await
                        .expect("bind");
                let local = listener.local_addr().expect("local_addr");
                *port_for_server.lock().expect("port lock") = Some(local.port());
                server_ready_clone.store(true, Ordering::Release);

                let (mut socket, _) = listener.accept().await.expect("accept");
                let mut scratch = [0_u8; 2048];
                let mut buffer = Vec::new();
                loop {
                    let read = socket.read(&mut scratch).await.expect("read req");
                    buffer.extend_from_slice(&scratch[..read]);
                    if buffer.windows(4).any(|window| window == b"\r\n\r\n") {
                        break;
                    }
                }
                assert!(
                    buffer.starts_with(b"GET /path HTTP/1.1\r\n"),
                    "request line: {buffer:?}"
                );
                socket
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello")
                    .await
                    .expect("write resp");
                socket.flush().await.expect("flush resp");
            });
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while !server_ready.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline, "server never bound");
            std::thread::sleep(Duration::from_millis(5));
        }
        let port = port_slot.lock().expect("port lock").expect("port set");

        let handle = core_shard::launch_with_lanes(CoreId(0), None, 2, 16).expect("launch");
        let done = Arc::new(AtomicBool::new(false));
        let done_clone = done.clone();
        let result_slot: Arc<Mutex<Option<(u16, bytes::Bytes)>>> = Arc::new(Mutex::new(None));
        let result_for_factory = result_slot.clone();

        handle
            .dispatch_factory(Box::new(move || {
                let done = done_clone.clone();
                let result_handle = result_for_factory.clone();
                Box::pin(async move {
                    let client = Client::from_value(json!({
                        "http": format!("http://127.0.0.1:{port}"),
                    }))
                    .expect("build client");
                    let response = client.call("GET", "/path").send().await.expect("send");
                    let status = response.status();
                    let body = response.bytes().await.expect("bytes");
                    *result_handle.lock().expect("result lock") = Some((status, body));
                    done.store(true, Ordering::Release);
                })
                    as std::pin::Pin<Box<dyn std::future::Future<Output = ()> + 'static>>
            }))
            .expect("dispatch_factory");

        let deadline = Instant::now() + Duration::from_secs(5);
        while !done.load(Ordering::Acquire) {
            assert!(
                Instant::now() < deadline,
                "client-on-prime roundtrip never completed"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        handle.shutdown_and_join().expect("shutdown");
        server_thread.join().expect("server join");

        let (status, body) = result_slot
            .lock()
            .expect("result lock")
            .take()
            .expect("result set");
        assert_eq!(status, 200);
        assert_eq!(&body[..], b"hello");
    }

    #[test]
    fn builder_holds_a_static_str_url_without_copying_it() {
        const URL: &str = "http://example.test/v1";
        let builder = Client::builder().http(URL);
        let (method, held) = builder.http_url.as_ref().expect("url held until build");
        assert_eq!(*method, "http");
        assert!(
            std::ptr::eq(held.as_ptr(), URL.as_ptr()),
            "no copy at the call"
        );
        let proxy: &'static str = "http://proxy.test:3128";
        let builder = Client::builder().proxy(proxy);
        let held = builder.proxy_url.as_ref().expect("proxy held until build");
        assert!(
            std::ptr::eq(held.as_ptr(), proxy.as_ptr()),
            "no copy at the call"
        );
    }

    #[test]
    fn non_utf8_url_is_a_build_error_naming_the_method() {
        let bad: &'static [u8] = &[0x68, 0x74, 0x74, 0x70, 0x3a, 0xff];
        let message = |outcome: Result<Client, ProximaError>| match outcome {
            Err(ProximaError::Config(text)) => text,
            other => panic!("expected a config error, got {:?}", other.map(|_| ())),
        };
        let http = message(Client::builder().http(bad).build());
        assert!(
            http.starts_with("`.http()` url is not valid UTF-8"),
            "{http}"
        );
        let https = message(Client::builder().https(bad).build());
        assert!(
            https.starts_with("`.https()` url is not valid UTF-8"),
            "{https}"
        );
        let proxy = message(Client::builder().http("http://a.test").proxy(bad).build());
        assert!(
            proxy.starts_with("`.proxy()` url is not valid UTF-8"),
            "{proxy}"
        );
        let direct = message(Client::http(bad));
        assert!(
            direct.starts_with("`.http()` url is not valid UTF-8"),
            "{direct}"
        );
    }

    #[cfg(all(
        any(unix, windows),
        feature = "http-prime-deps",
        feature = "runtime-prime"
    ))]
    mod url_check {
        use super::*;

        fn config_message(outcome: Result<Client, ProximaError>) -> Option<String> {
            match outcome {
                Ok(_) => None,
                Err(ProximaError::Config(text)) => Some(text),
                Err(other) => panic!("expected a config error, got {other:?}"),
            }
        }

        fn parser_message(url: &str, transport: Option<&str>) -> Option<String> {
            match proxima_http::http1::parse_h1_upstream_url(url, transport) {
                Ok(_) => None,
                Err(ProximaError::Config(text)) => Some(text),
                Err(other) => panic!("expected a config error, got {other:?}"),
            }
        }

        #[test]
        fn client_http_refuses_what_the_factory_refuses_with_its_message() {
            let cases = [
                (
                    "127.0.0.1:11434",
                    "parse url `127.0.0.1:11434`: relative URL without a base",
                ),
                (
                    "ftp://example.com",
                    "unsupported url scheme `ftp` (only http / https)",
                ),
                (
                    "unix:/x",
                    "unsupported url scheme `unix` (only http / https)",
                ),
                ("http://", "parse url `http://`: empty host"),
            ];
            for (url, message) in cases {
                let direct = config_message(Client::http(url));
                let discard = config_message(Client::http_discard(url));
                let built = config_message(Client::builder().http(url).build());
                assert_eq!(direct.as_deref(), Some(message), "Client::http {url}");
                assert_eq!(
                    discard.as_deref(),
                    Some(message),
                    "Client::http_discard {url}"
                );
                assert_eq!(built.as_deref(), Some(message), "builder {url}");
            }
        }

        #[test]
        fn tls_assertion_with_an_http_url_is_refused_at_build() {
            let url = "http://example.com";
            let message = format!(
                "url `{url}` is http:// but .tls() asserts the wire must be TLS; use an https:// url"
            );
            let built = config_message(Client::builder().http(url).tls().build());
            assert_eq!(built.as_deref(), Some(message.as_str()));
        }

        #[test]
        fn malformed_proxy_is_refused_at_build() {
            let built = config_message(
                Client::builder()
                    .http("https://api.example.test")
                    .proxy("not a url")
                    .build(),
            );
            assert!(
                built.is_some_and(|text| text.starts_with("parse proxy url `not a url`")),
                "a malformed proxy must be refused"
            );
        }

        #[test]
        fn builder_and_parser_agree_on_a_table_of_urls() {
            let cases = [
                ("http://127.0.0.1:8080", None),
                ("https://api.example.com/v1/", None),
                ("http://[::1]:9000", None),
                ("https://example.com", Some("tls")),
                ("127.0.0.1:11434", None),
                ("ftp://example.com", None),
                ("http://", None),
                ("http://example.com", Some("tls")),
            ];
            for (url, transport) in cases {
                let builder = Client::builder().http(url);
                let builder = if transport.is_some() {
                    builder.tls()
                } else {
                    builder
                };
                let built = config_message(builder.build());
                assert_eq!(built, parser_message(url, transport), "{url} {transport:?}");
            }
        }

        #[test]
        fn quic_routed_spec_skips_the_h1_check() {
            let client = Client::from_value(json!({"http": "127.0.0.1:4433", "transport": "quic"}));
            assert!(client.is_ok(), "h3-native owns quic urls");
        }

        #[test]
        fn from_value_refuses_a_bad_http_spec() {
            let outcome = Client::from_value(json!({"http": "no-scheme.example"}));
            assert!(config_message(outcome).is_some());
        }
    }
}
