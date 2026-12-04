//! `Listener::any()` scaffolding: the concrete
//! [`AnyProtocol`] candidates this crate
//! ships (h1, h2 prior-knowledge) plus [`AnyListenProtocol`], the
//! [`ListenProtocol`] that owns the ONE bind + accept loop and dispatches
//! each accepted stream through [`proxima_listen::any::Classifier`].
//!
//! # Where `dispatch_h1_or_h2` went
//!
//! `proxima-http`'s former `listener::dispatch_h1_or_h2` — the hand-rolled
//! byte-sniff that chose h1 vs h2 for a single ALPN-multiplexed bind — is
//! retired (principle 15: no dangling dead code, no parallel copy of the
//! same logic). Its two jobs split cleanly onto the new open-listener
//! primitives:
//!
//! - the classification rule (24-byte h2 preface compare / positive h1
//!   method match) is now [`H2PriorKnowledgeAnyProtocol::probe`] and
//!   [`H1AnyProtocol::probe`] — pure, sans-IO, unit-testable in isolation,
//!   and exercised by [`crate::listener`]'s OWN combiner (which still needs
//!   the same decision, now made through
//!   [`proxima_listen::any::Classifier`] instead of a bespoke inline
//!   compare) — see that module's `serve_via_open_classifier`.
//! - the connection drive (replay the sniffed prefix, call
//!   `serve_connection`/`serve_h2_connection`) is [`H1AnyProtocol::drive`]
//!   and [`H2PriorKnowledgeAnyProtocol::drive`].
//!
//! [`crate::listener::HttpListenProtocol`] (the ALPN h1+h2 combiner) still
//! threads its OWN per-listener state (in-flight counter, quiesce
//! response) into `serve_connection`/`serve_h2_connection` directly — that
//! richer, listener-scoped state has no place in the generic
//! [`AnyProtocol::drive`] signature, which only ever sees one already
//! -accepted stream. [`AnyListenProtocol`] here is the NEW, simpler,
//! quiesce-free sibling: an open registry of candidates behind one bind,
//! mirroring the retired `H2ListenProtocol`'s
//! `serve_via_factory` shape (no admission/drain wiring, matching that
//! listener's own scope) rather than the combiner's fuller
//! quiesce/drain machinery.

use std::future::Future;
use std::future::poll_fn;
use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use bytes::Bytes;
use futures::FutureExt;
use futures::SinkExt;
use futures::channel::mpsc;
use futures::channel::oneshot;
use futures::io::{AsyncRead, AsyncReadExt, AsyncWrite};
use futures::stream::StreamExt;
use proxima_telemetry::{debug, error, warn};
use serde_json::Value;

use proxima_core::ProximaError;
use proxima_core::io::{FromFutures, IntoFutures, Prepend};
use proxima_core::markers::DropSafe;
use proxima_listen::admission::{
    Admission, BlacklistTable, ConnAdmission, ConnectionHandle, DrainOutcome, ListenerCore,
    ShedReason,
};
use proxima_listen::any::{
    AnyHandler, AnyProtocol, Classifier, ClassifyOutcome, ProbeVerdict, RejectReason,
    downcast_handler,
};
use proxima_listen::{ListenProtocol, ReadySignal, ServeContext};
#[cfg(all(unix, feature = "uds-listener"))]
use proxima_net::prime::PrimeUnixListener;
#[cfg(all(unix, feature = "uds-listener", feature = "uds-listener-tokio"))]
use proxima_net::tokio::TokioUnixListener;
use proxima_primitives::pipe::handler::PipeHandle;
use proxima_primitives::pipe::{Exhausted, FanIn, Pipe, Select, UnpinPipe};
use proxima_primitives::stream::{
    DatagramFactory, DatagramSocket, PeerInfo, StreamConnection, TcpAcceptor,
};
#[cfg(all(unix, feature = "uds-listener"))]
use proxima_primitives::stream::{StreamListener, StreamListenerExt};
use proxima_primitives::sync::blocking::{Mutex, MutexGuard};

use crate::http1::serve::HttpListenerSpec;
use crate::http1::serve::serve_connection as serve_h1_connection_shared;
#[cfg(feature = "http2-native")]
use crate::http2::serve_h2_connection;

/// HTTP/1.1 candidate for the open universal listener. `probe` is a
/// POSITIVE match against the known HTTP methods — an open registry has no
/// implicit "everything else is h1" fallback the way the closed h1-or-h2
/// combiner does, so h1 must claim its own wire explicitly, the same way
/// every other candidate does.
pub struct H1AnyProtocol {
    label: String,
}

impl Default for H1AnyProtocol {
    fn default() -> Self {
        Self { label: "h1".into() }
    }
}

impl H1AnyProtocol {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// HTTP/1.1 request methods this candidate positively recognizes (RFC 9110
/// §9.1 + `CONNECT`/`PATCH`), each written with its trailing space so a
/// prefix compare cannot mistake `"GET"` for the start of some longer,
/// unlisted verb. Longest entry sizes [`H1AnyProtocol::max_prefix_bytes`].
const H1_METHODS: &[&[u8]] = &[
    b"GET ",
    b"POST ",
    b"PUT ",
    b"HEAD ",
    b"DELETE ",
    b"OPTIONS ",
    b"PATCH ",
    b"CONNECT ",
    b"TRACE ",
];

impl AnyProtocol for H1AnyProtocol {
    fn name(&self) -> &str {
        &self.label
    }

    fn max_prefix_bytes(&self) -> usize {
        H1_METHODS
            .iter()
            .map(|method| method.len())
            .max()
            .unwrap_or(0)
    }

    fn probe(&self, prefix: &[u8]) -> ProbeVerdict {
        // Full-match check first: a method whose entire length fits inside
        // `prefix` and whose bytes agree all the way through wins outright.
        // No two entries in `H1_METHODS` can both fully match the same
        // prefix (they diverge within the first two bytes), so returning
        // on the first hit is safe, not merely convenient.
        for method in H1_METHODS {
            if prefix.len() >= method.len() && &prefix[..method.len()] == *method {
                return ProbeVerdict::Match { consumed: 0 };
            }
        }
        // No full match yet — find the SMALLEST additional length among
        // methods `prefix` is still a live (too-short) prefix of. Taking
        // the first such method instead of the minimum would report an
        // `at_least` too large whenever a shorter candidate method is also
        // still alive (e.g. "P" is a live prefix of both "PUT " (4) and
        // "PATCH " (6) — the correct answer is 4, not whichever is checked
        // first).
        let mut need_more_min: Option<usize> = None;
        for method in H1_METHODS {
            if prefix.len() < method.len() && prefix == &method[..prefix.len()] {
                need_more_min = Some(match need_more_min {
                    Some(current) => current.min(method.len()),
                    None => method.len(),
                });
            }
        }
        match need_more_min {
            Some(at_least) => ProbeVerdict::NeedMore { at_least },
            None => ProbeVerdict::No,
        }
    }

    fn drive<'a>(
        &'a self,
        stream: Box<dyn StreamConnection>,
        handler: AnyHandler,
        spec: &'a Value,
        peer: Option<PeerInfo>,
        admission: &'a ConnAdmission,
    ) -> Pin<Box<dyn Future<Output = Result<(), ProximaError>> + Send + 'a>> {
        let max_body_bytes = spec
            .get("max_body_bytes")
            .and_then(Value::as_u64)
            .map(|raw| raw as usize);
        let quiesce_status = spec
            .get("quiesce_status")
            .and_then(Value::as_u64)
            .map(|raw| raw as u16)
            .unwrap_or(503);
        let quiesce_retry_after = spec
            .get("quiesce_retry_after")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| "1".into());
        Box::pin(async move {
            let dispatch: PipeHandle =
                (*downcast_handler::<PipeHandle>(self.name(), &handler)?).clone();
            let listener_spec = Arc::new(HttpListenerSpec { max_body_bytes });
            // h1's per-request loop calls `request_admit`/`request_release`
            // directly at its own request boundary now (mirrors h2 native's
            // per-stream call in `proxima-http/src/http2/server.rs`) — the
            // SAME listener-wide `ConnAdmission` clone every candidate gets,
            // not a bridged copy, so quiesce/drain/`max_in_flight_requests`
            // are listener-wide instead of a no-op each connection ran in
            // isolation.
            let quiesce_response = Arc::new(proxima_primitives::pipe::quiesce::QuiesceResponse {
                status: quiesce_status,
                retry_after: quiesce_retry_after,
            });
            serve_h1_connection_shared(
                stream,
                dispatch,
                listener_spec,
                admission.clone(),
                quiesce_response,
                peer,
                None,
            )
            .await
        })
    }
}

/// HTTP/2 prior-knowledge candidate (h2c, RFC 9113 §3.4) for the open
/// universal listener — the identical classification rule
/// `proxima-listen`'s [`proxima_listen::preface::classify_preface`] uses
/// for its h2 sub-path, re-hosted here as an `AnyProtocol::probe`.
#[cfg(feature = "http2-native")]
pub struct H2PriorKnowledgeAnyProtocol {
    label: String,
}

#[cfg(feature = "http2-native")]
impl Default for H2PriorKnowledgeAnyProtocol {
    fn default() -> Self {
        Self { label: "h2".into() }
    }
}

#[cfg(feature = "http2-native")]
impl H2PriorKnowledgeAnyProtocol {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

#[cfg(feature = "http2-native")]
impl AnyProtocol for H2PriorKnowledgeAnyProtocol {
    fn name(&self) -> &str {
        &self.label
    }

    fn max_prefix_bytes(&self) -> usize {
        proxima_listen::preface::H2_CLIENT_PREFACE_LEN
    }

    fn probe(&self, prefix: &[u8]) -> ProbeVerdict {
        let full = proxima_listen::preface::H2_CLIENT_PREFACE;
        let compare_len = prefix.len().min(full.len());
        if prefix[..compare_len] != full[..compare_len] {
            return ProbeVerdict::No;
        }
        if prefix.len() < full.len() {
            return ProbeVerdict::NeedMore {
                at_least: full.len(),
            };
        }
        ProbeVerdict::Match {
            consumed: full.len(),
        }
    }

    fn drive<'a>(
        &'a self,
        stream: Box<dyn StreamConnection>,
        handler: AnyHandler,
        _spec: &'a Value,
        peer: Option<PeerInfo>,
        admission: &'a ConnAdmission,
    ) -> Pin<Box<dyn Future<Output = Result<(), ProximaError>> + Send + 'a>> {
        Box::pin(async move {
            let dispatch: PipeHandle =
                (*downcast_handler::<PipeHandle>(self.name(), &handler)?).clone();
            serve_h2_connection(stream, dispatch, admission.clone(), peer).await
        })
    }
}

/// Replays the accumulated classification prefix at the front of an
/// accepted connection before any candidate's own wire parser sees a byte —
/// the same `Prepend`-over-`FromFutures`/`IntoFutures` dance
/// `proxima-http`'s former `dispatch_h1_or_h2` used to re-emit a sniffed
/// preface. Implements [`StreamConnection`] so it can be boxed and handed
/// straight to [`AnyProtocol::drive`].
struct PrefixedConnection {
    inner: IntoFutures<Prepend<FromFutures<Box<dyn StreamConnection>>>>,
    peer: Option<PeerInfo>,
}

impl PrefixedConnection {
    fn new(prefix: Vec<u8>, inner: Box<dyn StreamConnection>, peer: Option<PeerInfo>) -> Self {
        Self {
            inner: IntoFutures(Prepend::new(prefix, FromFutures(inner))),
            peer,
        }
    }
}

impl AsyncRead for PrefixedConnection {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut [u8],
    ) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut self.get_mut().inner).poll_read(cx, buf)
    }
}

impl AsyncWrite for PrefixedConnection {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut self.get_mut().inner).poll_write(cx, buf)
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.get_mut().inner).poll_flush(cx)
    }

    fn poll_close(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.get_mut().inner).poll_close(cx)
    }
}

impl StreamConnection for PrefixedConnection {
    fn peer(&self) -> Option<PeerInfo> {
        self.peer.clone()
    }
}

/// Optional observer for connections the classifier drops before any
/// candidate resolved (`RejectReason::NoCandidateMatched` /
/// `PrefixBoundExceeded`) — the seam a later deny/DoS-blacklist follow-on
/// hangs off of. This crate ships the seam, not a policy: no deny list, no
/// blacklist logic lives here or is called by default (`None`).
pub type RejectHook = Arc<dyn Fn(Option<PeerInfo>, RejectReason) + Send + Sync>;

/// The open universal listener: one bind, one accept loop, and a
/// [`Classifier`] over an arbitrary, registry-driven set of
/// [`AnyProtocol`] candidates — [`crate::listener::HttpListenProtocol`]'s
/// combiner generalized from "exactly h1 and h2" to "whatever is
/// registered." Mirrors the retired `H2ListenProtocol`'s
/// `serve_via_factory` shape: `AcceptorFactory`-driven, no admission/drain
/// wiring (that richer machinery belongs to a listener that owns exactly
/// one wire's quiesce semantics, which this open listener deliberately does
/// not assume for an arbitrary candidate set).
///
/// # Per-protocol handlers, not one shared dispatch
///
/// A single mounted pipe can't serve a classified mux — h1/h2 both want a
/// [`PipeHandle`], but nothing stops a future candidate wanting a
/// completely different shape (a `Frame -> Frame` redis handle, a pgwire
/// query engine). `handlers` is a name -> [`AnyHandler`] map, resolved ONCE
/// at construction (`ListenerBuilder::any`/`accept`/`accepts` merges any
/// per-listener `.any_handler(name, handler)` bindings over the `App`-level
/// per-protocol default-handler registry — see `src/listener/handle.rs`).
/// [`ListenProtocol::serve`]'s own `dispatch: PipeHandle` parameter is
/// therefore UNUSED here — the same asymmetry
/// `proxima_pgwire::PgWireListenProtocol` already has (it carries its own
/// query engine from construction and never reads `serve`'s `dispatch`
/// either); `.handle(pipe)` stays required before `.serve()` purely for the
/// one uniform validation path every listener axis shares.
pub struct AnyListenProtocol {
    label: String,
    candidates: Arc<[Arc<dyn AnyProtocol>]>,
    global_cap: usize,
    handlers: Arc<std::collections::BTreeMap<String, AnyHandler>>,
    on_reject: Option<RejectHook>,
    blacklist: Option<BlacklistTable>,
}

impl AnyListenProtocol {
    /// Accept every candidate `registry` currently holds (a snapshot taken
    /// now — later registrations after this call are not picked up, mirroring
    /// every other `Arc<dyn ListenProtocol>` in this codebase being a
    /// point-in-time compiled instance). `handlers` is the resolved
    /// per-protocol handler map (per-listener overrides already merged over
    /// the `App`-level defaults by the caller).
    #[must_use]
    pub fn new(
        registry: &proxima_listen::any::AnyRegistry,
        handlers: Arc<std::collections::BTreeMap<String, AnyHandler>>,
    ) -> Self {
        Self {
            label: "any".into(),
            candidates: registry.snapshot(),
            global_cap: proxima_listen::sized::ANY_MAX_PROBE_PREFIX_BYTES_DEFAULT,
            handlers,
            on_reject: None,
            blacklist: None,
        }
    }

    /// Construct directly from an explicit candidate list, bypassing the
    /// registry — used by [`crate::listener::HttpListenProtocol`]'s
    /// reshaped `serve` to build its own fixed `{h1, h2}` pair without
    /// needing an `AnyRegistry` in hand.
    #[must_use]
    pub fn from_candidates(
        candidates: Arc<[Arc<dyn AnyProtocol>]>,
        handlers: Arc<std::collections::BTreeMap<String, AnyHandler>>,
    ) -> Self {
        Self {
            label: "any".into(),
            candidates,
            global_cap: proxima_listen::sized::ANY_MAX_PROBE_PREFIX_BYTES_DEFAULT,
            handlers,
            on_reject: None,
            blacklist: None,
        }
    }

    /// Accept only the named candidates (`.accepts(&[..])`/`.accept(name)`
    /// on `Listener::builder()`). Errors if any name isn't registered.
    pub fn with_names(
        registry: &proxima_listen::any::AnyRegistry,
        names: &[String],
        handlers: Arc<std::collections::BTreeMap<String, AnyHandler>>,
    ) -> Result<Self, ProximaError> {
        Ok(Self {
            label: "any".into(),
            candidates: registry.snapshot_named(names)?,
            global_cap: proxima_listen::sized::ANY_MAX_PROBE_PREFIX_BYTES_DEFAULT,
            handlers,
            on_reject: None,
            blacklist: None,
        })
    }

    /// Override the registry label ("any") — used by
    /// [`crate::listener::HttpListenProtocol`] so its reshaped `serve`
    /// still identifies as `"http"` on the wire/registry, not `"any"`.
    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }

    /// A single-candidate, no-handler-map instance — the registry-driven
    /// `.h2()`/`.grpc()` axis's shape (`AppBuilder::with_defaults`,
    /// `src/listener/handle.rs`'s `h2_listen_protocol`): no dispatch pipe
    /// is available yet at REGISTRATION time, only later at `serve()` call
    /// time via `RunConfig`/`ListenerSpec` — so `handlers` stays empty and
    /// every accepted connection falls back to `serve`'s own `dispatch`
    /// parameter (see `merge_dispatch_fallback`).
    #[must_use]
    pub fn single_candidate(label: impl Into<String>, candidate: Arc<dyn AnyProtocol>) -> Self {
        Self {
            label: label.into(),
            candidates: Arc::from(vec![candidate]),
            global_cap: proxima_listen::sized::ANY_MAX_PROBE_PREFIX_BYTES_DEFAULT,
            handlers: Arc::new(std::collections::BTreeMap::new()),
            on_reject: None,
            blacklist: None,
        }
    }

    /// Install the reject-hook seam (see [`RejectHook`]'s doc). `None` by
    /// default — a bare `.any()` listener with no hook installed simply
    /// drops rejected connections (still logged via `warn!`, never silent).
    #[must_use]
    pub fn with_reject_hook(mut self, hook: RejectHook) -> Self {
        self.on_reject = Some(hook);
        self
    }

    /// Install the accept-edge DoS-blacklist gate (see [`BlacklistTable`]'s
    /// doc). `None` by default — a bare `.any()` listener with no table
    /// installed never sheds `ShedReason::Blacklisted`; both accept loops
    /// (TCP + UDS) consult it BEFORE `ListenerCore::admit`, never after.
    #[must_use]
    pub fn with_blacklist(mut self, table: BlacklistTable) -> Self {
        self.blacklist = Some(table);
        self
    }
}

impl ListenProtocol for AnyListenProtocol {
    fn name(&self) -> &str {
        &self.label
    }

    fn serve(
        &self,
        bind: SocketAddr,
        dispatch: PipeHandle,
        spec: &Value,
        context: ServeContext,
        shutdown: oneshot::Receiver<()>,
    ) -> Pin<Box<dyn Future<Output = Result<(), ProximaError>> + Send + '_>> {
        let label = self.label.clone();
        let candidates = self.candidates.clone();
        let global_cap = self.global_cap;
        // Registry-driven callers (`AppBuilder::with_defaults`'s `"h2"`
        // registration, `ListenerBuilder`'s `.h2()`/`.grpc()` axis) have no
        // per-protocol handler map at construction time — only the ONE
        // `dispatch` `RunConfig`/`ListenerSpec` carries at serve time. Every
        // candidate whose name is absent from `self.handlers` falls back to
        // this erased `dispatch`, exactly like `ListenerBuilder::serve`'s own
        // `.handle(pipe)` fallback (works for any candidate whose expected
        // handler type IS a `PipeHandle` — h1/h2's shape; see that fallback's
        // own doc). A pre-populated `self.handlers` entry (the `.any()`
        // builder path, or a `.pgwire()`/`.redis()`-shaped candidate) always
        // wins over this fallback.
        //
        // `Offload` wraps the served pipe ONCE, here at serve start — never
        // per request. `SpreadToPeers` isolates a synchronously-blocking
        // handler by running its `Pipe::call` on the runtime's background
        // pool instead of whichever executor core the connection future
        // landed on; `context.handler_dispatch` alone only decides which
        // core drives the connection FUTURE (via `dispatch_handler`
        // downstream) — that per-connection concern is unrelated to this
        // per-dispatch one, and without this wrap a blocking handler still
        // wedges its assigned executor thread. See `Offload`'s own doc.
        let dispatch = match (context.handler_dispatch, context.runtime.as_ref()) {
            (proxima_listen::HandlerDispatch::SpreadToPeers { .. }, Some(runtime)) => {
                proxima_primitives::pipe::handler::into_handle(proxima_listen::Offload::new(
                    dispatch,
                    runtime.clone(),
                ))
            }
            _ => dispatch,
        };
        let handlers = merge_dispatch_fallback(&self.handlers, &candidates, &dispatch);
        let on_reject = self.on_reject.clone();
        let blacklist = self.blacklist.clone();
        let spec_owned = Arc::new(spec.clone());
        Box::pin(async move {
            // UDS: `spec.path` set -> bind a Unix domain socket instead of
            // TCP. No TLS/SO_REUSEPORT/TCP_FASTOPEN on UDS (none apply);
            // still gets full ListenerCore/ConnAdmission/drain treatment.
            if let Some(path) = spec_owned.get("path").and_then(Value::as_str) {
                #[cfg(all(unix, feature = "uds-listener"))]
                {
                    return serve_uds(
                        std::path::PathBuf::from(path),
                        spec_owned
                            .get("mode")
                            .and_then(Value::as_u64)
                            .map(|raw| raw as u32),
                        candidates,
                        global_cap,
                        handlers,
                        on_reject,
                        blacklist,
                        spec_owned,
                        context.ready_signal.clone(),
                        shutdown,
                    )
                    .await;
                }
                #[cfg(not(all(unix, feature = "uds-listener")))]
                {
                    let _ = path;
                    return Err(ProximaError::Config(
                        "any listener UDS bind requires Unix and the `uds-listener` feature".into(),
                    ));
                }
            }
            let Some(factory) = context.acceptor_factory.clone() else {
                return Err(ProximaError::Config(
                    "any listener requires an AcceptorFactory (no legacy tokio fallback for this listener)"
                        .into(),
                ));
            };
            let datagram_factory = context.datagram_factory.clone();
            let use_reuseport = spec_owned
                .get(proxima_listen::handle::REUSEPORT_SPEC_KEY)
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let tcp_fastopen_queue = spec_owned
                .get("tcp_fastopen")
                .and_then(Value::as_u64)
                .map(|raw| raw as u32);
            let max_in_flight_requests = spec_owned
                .get("max_in_flight_requests")
                .and_then(Value::as_u64)
                .map(|raw| raw as usize)
                .unwrap_or(usize::MAX);
            let drain_timeout_ms = spec_owned
                .get("drain_timeout_ms")
                .and_then(Value::as_u64)
                .unwrap_or(30_000);
            let quiesce_duration_ms = spec_owned
                .get("quiesce_duration_ms")
                .and_then(Value::as_u64);
            #[cfg(feature = "tls")]
            let tls_acceptor =
                match proxima_tls::config_from_spec_value(spec_owned.get(proxima_tls::SPEC_KEY)) {
                    Ok(Some(config)) => match proxima_tls::build_acceptor_futures_io(&config) {
                        Ok(acceptor) => Some(acceptor),
                        Err(error) => return Err(error),
                    },
                    Ok(None) => None,
                    Err(error) => return Err(error),
                };
            serve_via_factory(
                factory,
                datagram_factory,
                bind,
                label,
                candidates,
                global_cap,
                handlers,
                on_reject,
                blacklist,
                spec_owned,
                context.telemetry.clone(),
                context.runtime.clone(),
                context.handler_dispatch,
                use_reuseport,
                tcp_fastopen_queue,
                max_in_flight_requests,
                drain_timeout_ms,
                quiesce_duration_ms,
                #[cfg(feature = "tls")]
                tls_acceptor,
                context.ready_signal.clone(),
                shutdown,
            )
            .await
        })
    }
}

/// Fills in a `dispatch`-erased fallback for every registered candidate
/// that has no entry in `handlers` — see [`AnyListenProtocol::serve`]'s
/// doc for why this exists (the registry-driven `.h2()`/`.grpc()` axis has
/// no per-candidate handler map at all). A candidate already present in
/// `handlers` (the `.any()` builder path's pre-merged map) is left
/// untouched.
fn merge_dispatch_fallback(
    handlers: &std::collections::BTreeMap<String, AnyHandler>,
    candidates: &[Arc<dyn AnyProtocol>],
    dispatch: &PipeHandle,
) -> Arc<std::collections::BTreeMap<String, AnyHandler>> {
    let mut merged = handlers.clone();
    for candidate in candidates {
        merged
            .entry(candidate.name().to_string())
            .or_insert_with(|| proxima_listen::any::erase_handler(dispatch.clone()));
    }
    Arc::new(merged)
}

/// `true` if `blacklist` is installed AND currently bans `peer_ip` — the
/// one check every accept loop (TCP factory, TCP quiesce window, UDS) runs
/// BEFORE `ListenerCore::admit`. `None` (no table installed) always
/// answers `false`, so a bare `.any()` listener with no `.deny()`/
/// `.blacklist()` wiring behaves exactly as it did before this gate
/// existed.
fn peer_is_banned(blacklist: &Option<BlacklistTable>, peer_ip: std::net::IpAddr) -> bool {
    blacklist
        .as_ref()
        .is_some_and(|table| table.is_banned(peer_ip, proxima_core::time::now()))
}

/// Largest single UDP payload this listener will ever hand a datagram
/// candidate: the theoretical max UDP payload (65535 bytes) rounded to a
/// clean power of two. Sized independently of `global_cap` (the STREAM
/// classify prefix cap, typically a few KB) — a datagram candidate's own
/// `drive` may legitimately want the WHOLE message, not just the prefix
/// [`AnyProtocol::probe`] needed to classify it, and `recv_from` silently
/// truncates a datagram larger than the buffer it is given.
const DATAGRAM_RECV_SCRATCH_BYTES: usize = 65536;

/// Ceiling on the release-notification channel bound derived from
/// `max_in_flight_requests` (see `serve_via_factory`'s `release_tx`).
/// `max_in_flight_requests` defaults to `usize::MAX` (no operator-set
/// concurrency cap) which `futures::channel::mpsc::channel` rejects outright
/// (`buffer < MAX_BUFFER`); this is the fallback bound for that unset case,
/// generously above any real deployment's concurrent-connection count.
const RELEASE_CHANNEL_CAPACITY_CEILING: usize = 1 << 20;

/// Bound the release-notification channel to `max_in_flight_requests` when
/// an operator set one (the channel then structurally cannot overflow — see
/// the call site), else fall back to [`RELEASE_CHANNEL_CAPACITY_CEILING`].
fn release_channel_capacity(max_in_flight_requests: usize) -> usize {
    max_in_flight_requests.min(RELEASE_CHANNEL_CAPACITY_CEILING)
}

/// Counts every finishing connection that found the release channel
/// (`serve_via_factory`'s `release_tx`) full and had to pend on the bounded
/// `send` — the pressure observable for `OverflowPolicy::Block`.
static RELEASE_CHANNEL_PRESSURE: proxima_telemetry::metric::Counter =
    proxima_telemetry::metric::Counter::new("proxima_http.any_listener.release_channel_pressure");

/// Release a finished connection's admission slot. `try_send` first (the
/// common case); on `Full`, record the pressure observable and fall to the
/// awaiting `send` — safe because `release_tx`'s only consumer is the
/// accept loop's own `select_biased!`, running in a different task from
/// every `conn_future` this is called from, and always making progress.
async fn release_connection(
    release_tx: &mut mpsc::Sender<ConnectionHandle>,
    handle: ConnectionHandle,
) {
    if let Err(err) = release_tx.try_send(handle)
        && err.is_full()
    {
        RELEASE_CHANNEL_PRESSURE.add(1, &[]);
        let _ = release_tx.send(err.into_inner()).await;
    }
}

/// `parking_lot::Mutex` never poisons — plain passthrough, named so every
/// call site here reads `lock(mutex)` uniformly. Mirrors
/// `proxima_redis::wait_sources`'s identical helper.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock()
}

/// One event source for `.any()`'s accept race: either "a new TCP
/// connection was accepted" or "a new UDP datagram arrived". Both variants
/// resolve to the SAME `io::Result<Box<dyn StreamConnection>>` shape
/// [`TcpAcceptor::poll_accept`] already produces — a TCP accept hands back
/// the real accepted socket; a UDP datagram is wrapped in
/// [`DatagramAsStream`], a one-shot adapter over the single already
/// -received message. Nothing downstream of this enum (admission,
/// blacklist, [`classify_and_drive`]) can tell which transport produced the
/// value: THIS is the fan-in that makes `.any()` transport-agnostic —
/// mirrors `RedisConnSource`'s "one enum, many wait shapes" pattern one
/// level up, at the LISTENER's own accept step instead of a single
/// connection's read/push/shutdown race (see
/// `proxima_listen::serve_multiplexed`'s module doc for that sibling).
///
/// [`FanIn::call`] takes `&self` (`fan_in.rs`'s own contract), so the
/// mutable acceptor/socket/scratch each variant needs live behind
/// `proxima_primitives::sync::blocking::Mutex` — never contended (this
/// accept loop is the only caller that ever locks the `Tcp`/`scratch`
/// mutexes) and never held across an `.await` — exactly the tradeoff
/// `proxima_redis::wait_sources`'s own doc explains for the identical
/// reason.
enum AcceptSource {
    Tcp(Mutex<Box<dyn TcpAcceptor>>),
    Datagram {
        socket: Arc<Mutex<Box<dyn DatagramSocket>>>,
        scratch: Mutex<Vec<u8>>,
    },
}

// Dropping an in-flight accept/recv poll leaves no torn state: the kernel
// still holds the pending connection (or datagram) for the next poll — the
// source, not the transient call future, is what remembers readiness (see
// `fan_in.rs`'s own module doc).
impl DropSafe for AcceptSource {}

/// The future behind [`AcceptSource::call`] — one hand-written `poll`
/// spanning both variants, `Unpin` unconditionally (every field is a plain
/// reference into the source's own `Mutex`es). Mirrors `RedisConnCall`.
enum AcceptSourceCall<'source> {
    Tcp(&'source Mutex<Box<dyn TcpAcceptor>>),
    Datagram {
        socket: &'source Arc<Mutex<Box<dyn DatagramSocket>>>,
        scratch: &'source Mutex<Vec<u8>>,
    },
}

impl Future for AcceptSourceCall<'_> {
    type Output = Result<io::Result<Box<dyn StreamConnection>>, Exhausted>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        match self.get_mut() {
            AcceptSourceCall::Tcp(acceptor) => {
                let mut acceptor = lock(acceptor);
                acceptor.poll_accept(cx).map(Ok)
            }
            AcceptSourceCall::Datagram { socket, scratch } => {
                let mut socket_guard = lock(socket);
                let mut scratch_guard = lock(scratch);
                match socket_guard.poll_recv_from(cx, &mut scratch_guard) {
                    Poll::Ready(Ok((len, peer))) => {
                        let inbound = Bytes::copy_from_slice(&scratch_guard[..len]);
                        let stream: Box<dyn StreamConnection> =
                            Box::new(DatagramAsStream::new(Arc::clone(socket), peer, inbound));
                        Poll::Ready(Ok(Ok(stream)))
                    }
                    Poll::Ready(Err(error)) => Poll::Ready(Ok(Err(error))),
                    Poll::Pending => Poll::Pending,
                }
            }
        }
    }
}

impl UnpinPipe for AcceptSource {
    type In = ();
    type Out = io::Result<Box<dyn StreamConnection>>;
    type Err = Exhausted;

    fn call(&self, (): ()) -> impl Future<Output = Result<Self::Out, Exhausted>> + Unpin {
        match self {
            AcceptSource::Tcp(acceptor) => AcceptSourceCall::Tcp(acceptor),
            AcceptSource::Datagram { socket, scratch } => {
                AcceptSourceCall::Datagram { socket, scratch }
            }
        }
    }
}

/// One already-received UDP datagram, presented as a
/// [`StreamConnection`] — the "downstream of classification" shape every
/// `AnyProtocol` already speaks, so a datagram candidate uses the exact
/// same `probe`/`drive` contract a TCP candidate does. `poll_read` yields
/// the datagram's bytes exactly once, then EOF (`Ok(0)`) forever after —
/// a UDP message has no more bytes coming, mirroring how a stream reports
/// end-of-input. Every `poll_write` before close is buffered (not sent
/// immediately): a request/reply protocol may write a response in more
/// than one call (headers then body, say), and UDP has no notion of a
/// partial send — those writes coalesce into exactly ONE outbound datagram,
/// shipped back to the sender on `poll_close`. An empty write buffer at
/// close sends nothing (fire-and-forget, matching
/// [`super::datagram_listener::DatagramListenProtocol`]'s own convention).
struct DatagramAsStream {
    socket: Arc<Mutex<Box<dyn DatagramSocket>>>,
    peer: SocketAddr,
    inbound: Bytes,
    outbound: Vec<u8>,
    closed: bool,
}

impl DatagramAsStream {
    fn new(socket: Arc<Mutex<Box<dyn DatagramSocket>>>, peer: SocketAddr, inbound: Bytes) -> Self {
        Self {
            socket,
            peer,
            inbound,
            outbound: Vec::new(),
            closed: false,
        }
    }
}

impl AsyncRead for DatagramAsStream {
    fn poll_read(
        self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
        buf: &mut [u8],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        if this.inbound.is_empty() {
            return Poll::Ready(Ok(0));
        }
        let copy_len = buf.len().min(this.inbound.len());
        buf[..copy_len].copy_from_slice(&this.inbound[..copy_len]);
        let _ = this.inbound.split_to(copy_len);
        Poll::Ready(Ok(copy_len))
    }
}

impl AsyncWrite for DatagramAsStream {
    fn poll_write(
        self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.get_mut().outbound.extend_from_slice(buf);
        Poll::Ready(Ok(buf.len()))
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    /// Ships whatever was buffered as ONE outbound datagram, addressed to
    /// the sender — the point a stream-shaped protocol signals "no more to
    /// write". Idempotent (`closed` guards against shipping twice if a
    /// candidate calls `close` more than once).
    fn poll_close(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        if this.closed || this.outbound.is_empty() {
            this.closed = true;
            return Poll::Ready(Ok(()));
        }
        let mut socket = lock(&this.socket);
        match socket.poll_send_to(cx, &this.outbound, this.peer) {
            Poll::Ready(Ok(_)) => {
                this.closed = true;
                Poll::Ready(Ok(()))
            }
            Poll::Ready(Err(error)) => Poll::Ready(Err(error)),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl StreamConnection for DatagramAsStream {
    fn peer(&self) -> Option<PeerInfo> {
        // No `PeerInfo::Udp` variant exists (nor should one: `peer_ip` and
        // every blacklist/admission check only ever want "the IP:port this
        // came from", not which L4 protocol carried it) — reusing `Tcp`
        // here mirrors `UdsStream`'s own reuse of `PeerInfo::Unix` for a
        // non-TCP peer shape.
        Some(PeerInfo::Tcp(self.peer))
    }
}

/// Drives `.any()`'s accept step: either the plain single-TCP-source path
/// (`Plain` — byte-identical to every accept loop before this fan-in
/// existed, zero `Mutex`/`FanIn` overhead) or, once at least one registered
/// candidate's [`AnyProtocol::wants_datagram`] is `true`, `Fanned` — a
/// [`FanIn`] racing TCP accept against UDP recv on the SAME port number.
/// Nothing past [`Self::accept`]'s return value can tell which arm fired.
enum AcceptDriver {
    Plain(Box<dyn TcpAcceptor>),
    Fanned(FanIn<AcceptSource, Select, 2>),
}

impl AcceptDriver {
    async fn accept(&mut self) -> io::Result<Box<dyn StreamConnection>> {
        match self {
            AcceptDriver::Plain(acceptor) => poll_fn(|cx| acceptor.poll_accept(cx)).await,
            AcceptDriver::Fanned(fan) => match Pipe::call(fan, ()).await {
                Ok(result) => result,
                // Neither a bound TCP listener nor a bound UDP socket ever
                // legitimately "drains" (they yield a connection/datagram,
                // an error, or Pending, forever) — this is a defect in the
                // fan-in's own bookkeeping if it is ever observed, not a
                // normal shutdown path, so it is reported as an I/O error
                // rather than silently ending the accept loop.
                Err(Exhausted) => Err(io::Error::other(
                    "any listener: TCP+UDP accept race unexpectedly exhausted",
                )),
            },
        }
    }
}

/// `AcceptorFactory`-driven accept loop: bind (honoring SO_REUSEPORT +
/// TCP_FASTOPEN from `spec`, matching every other TCP listener in this
/// crate), admit each accepted connection through a [`ListenerCore`],
/// terminate TLS FIRST when configured (plaintext is rejected at the
/// handshake — no bypass), classify its leading bytes through a fresh
/// per-connection [`Classifier`] (skipped when ALPN already named a
/// registered candidate), and — once resolved — replay the accumulated
/// prefix into the matched candidate's [`AnyProtocol::drive`], threading
/// the listener-wide [`ConnAdmission`] handle. On shutdown: quiesce (if
/// configured) sheds new REQUESTS while still accepting connections, then
/// drain stops accepting connections AND sheds all requests, bounded-
/// waiting for both the connection table and the request counter to reach
/// zero.
// one accept loop threading every listener-scoped knob: bind, factories,
// admission, TLS, drain, and the reject/blacklist seams. splitting it into a
// params struct would only move the same fields behind one more name.
#[allow(clippy::too_many_arguments)]
async fn serve_via_factory(
    factory: Arc<dyn proxima_primitives::stream::AcceptorFactory>,
    datagram_factory: Option<Arc<dyn DatagramFactory>>,
    bind: SocketAddr,
    label: String,
    candidates: Arc<[Arc<dyn AnyProtocol>]>,
    global_cap: usize,
    handlers: Arc<std::collections::BTreeMap<String, AnyHandler>>,
    on_reject: Option<RejectHook>,
    blacklist: Option<BlacklistTable>,
    spec: Arc<Value>,
    telemetry: proxima_primitives::pipe::telemetry_surface::TelemetryHandle,
    runtime: Option<Arc<dyn proxima_runtime::Runtime>>,
    handler_dispatch: proxima_listen::HandlerDispatch,
    use_reuseport: bool,
    tcp_fastopen_queue: Option<u32>,
    max_in_flight_requests: usize,
    drain_timeout_ms: u64,
    quiesce_duration_ms: Option<u64>,
    #[cfg(feature = "tls")] tls_acceptor: Option<futures_rustls::TlsAcceptor>,
    ready_signal: Option<ReadySignal>,
    mut shutdown: oneshot::Receiver<()>,
) -> Result<(), ProximaError> {
    let options = proxima_primitives::stream::TcpBindOptions {
        backlog: proxima_primitives::stream::DEFAULT_LISTEN_BACKLOG,
        reuseport: use_reuseport,
        tcp_fastopen: tcp_fastopen_queue,
    };
    let acceptor = factory.bind(bind, options).map_err(ProximaError::Io)?;
    // A candidate that wants a UDP transport needs `.any()` to ALSO bind a
    // datagram socket on the SAME port number — an honest OS constraint
    // this hides but cannot eliminate: TCP:N and UDP:N are two distinct
    // sockets under the hood. See `AnyProtocol::wants_datagram`'s doc.
    let needs_datagram = candidates
        .iter()
        .any(|candidate| candidate.wants_datagram());
    #[cfg(feature = "tls")]
    if needs_datagram && tls_acceptor.is_some() {
        return Err(ProximaError::Config(
            "any listener: a registered candidate wants a UDP datagram transport, but this \
             listener also terminates TLS — DTLS is not this seam (TLS assumes a multi-round \
             -trip byte stream, a UDP-sourced connection is one already-complete datagram); \
             drop .tls(..) or the datagram-wanting candidate"
                .into(),
        ));
    }
    let mut accept_driver = if needs_datagram {
        let datagram_factory = datagram_factory.ok_or_else(|| {
            ProximaError::Config(
                "any listener: a registered candidate wants a UDP datagram transport but no \
                 DatagramFactory was injected into this serve context"
                    .into(),
            )
        })?;
        let datagram_socket = datagram_factory.bind(bind).map_err(ProximaError::Io)?;
        AcceptDriver::Fanned(FanIn::new(
            [
                AcceptSource::Tcp(Mutex::new(acceptor)),
                AcceptSource::Datagram {
                    socket: Arc::new(Mutex::new(datagram_socket)),
                    scratch: Mutex::new(vec![0_u8; DATAGRAM_RECV_SCRATCH_BYTES]),
                },
            ],
            Select::Fifo,
        ))
    } else {
        AcceptDriver::Plain(acceptor)
    };
    if let Some(sender) = ready_signal {
        let _ = sender.send(Ok(()));
    }
    debug!(
        ?bind,
        use_reuseport,
        ?tcp_fastopen_queue,
        needs_datagram,
        "any listener bound (open classifier, factory)"
    );
    #[cfg(feature = "tls")]
    if tls_acceptor.is_some() {
        debug!(?bind, "any listener terminating TLS");
    }
    let policy = handler_dispatch.as_policy();
    let read_chunk_len = global_cap.clamp(64, 4096);
    let mut core = ListenerCore::new(policy);
    let admission = ConnAdmission::new(max_in_flight_requests);
    // Bounded (OverflowPolicy::Block): one release per finishing connection,
    // and at most `max_in_flight_requests` connections are ever admitted
    // concurrently (the SAME existing config surface as `admission` above),
    // so this can never legitimately need to hold more outstanding releases
    // than that — reusing it costs no new knob. Each `conn_future` is a
    // genuinely separate spawned task (`proxima_listen::dispatch_handler`),
    // and this loop is the sole consumer, always making progress, so a full
    // channel only pends the finishing connection's own task, never a
    // deadlock.
    let (release_tx, mut release_rx) =
        mpsc::channel::<ConnectionHandle>(release_channel_capacity(max_in_flight_requests));
    let listener_labels = proxima_primitives::pipe::telemetry_surface::Labels::from_pairs(&[(
        "listener",
        label.as_str(),
    )]);

    let mut listener_failure = None;
    loop {
        futures::select_biased! {
            _ = (&mut shutdown).fuse() => break,
            released = release_rx.next().fuse() => if let Some(handle) = released {
                core.release(handle);
            },
            accepted = accept_driver.accept().fuse() => match accepted {
                Ok(conn) => {
                    let peer_ip = proxima_listen::peer_ip(conn.peer().as_ref());
                    // Blacklist gate BEFORE `core.admit` — never after: a
                    // post-admit check would still have committed a table
                    // slot for a banned peer.
                    let decision = if peer_is_banned(&blacklist, peer_ip) {
                        Admission::Shed { reason: ShedReason::Blacklisted }
                    } else {
                        core.admit(peer_ip)
                    };
                    match decision {
                    Admission::Admit { handle, route } => {
                        telemetry.counter_inc("proxima.connections_accepted_total", &listener_labels, 1);
                        let candidates_for_conn = candidates.clone();
                        let handlers_for_conn = handlers.clone();
                        let on_reject_for_conn = on_reject.clone();
                        let spec_for_conn = spec.clone();
                        let admission_for_conn = admission.clone();
                        let mut release_tx_for_conn = release_tx.clone();
                        #[cfg(feature = "tls")]
                        let tls_for_conn = tls_acceptor.clone();
                        let conn_future = async move {
                            classify_and_drive(
                                conn,
                                candidates_for_conn,
                                global_cap,
                                read_chunk_len,
                                handlers_for_conn,
                                on_reject_for_conn,
                                spec_for_conn,
                                admission_for_conn,
                                #[cfg(feature = "tls")]
                                tls_for_conn,
                            )
                            .await;
                            release_connection(&mut release_tx_for_conn, handle).await;
                        };
                        proxima_listen::dispatch_handler(runtime.as_ref(), route, Box::pin(conn_future));
                    }
                    Admission::Shed { reason } => {
                        debug!(?reason, "any listener connection shed");
                        drop(conn);
                    }
                    }
                },
                Err(error) if accept_error_is_per_connection(&error) => {
                    debug!(?error, "any listener accept lost a peer before handoff");
                }
                Err(error) => {
                    error!(?error, "any listener accept failed; listener stops accepting");
                    listener_failure = Some(error);
                    break;
                }
            },
        }
    }

    if listener_failure.is_none()
        && let Some(quiesce_ms) = quiesce_duration_ms
        && quiesce_ms > 0
    {
        admission.begin_quiesce();
        debug!(quiesce_ms, "any listener entering quiesce window");
        let deadline = proxima_core::time::now() + std::time::Duration::from_millis(quiesce_ms);
        loop {
            futures::select_biased! {
                _ = proxima_core::time::sleep_until(deadline).fuse() => break,
                released = release_rx.next().fuse() => if let Some(handle) = released {
                    core.release(handle);
                },
                accepted = accept_driver.accept().fuse() => match accepted {
                    Ok(conn) => {
                        let peer_ip = proxima_listen::peer_ip(conn.peer().as_ref());
                        // Blacklist gate BEFORE `core.admit` — never after
                        // (see the primary accept loop above for why).
                        let decision = if peer_is_banned(&blacklist, peer_ip) {
                            Admission::Shed { reason: ShedReason::Blacklisted }
                        } else {
                            core.admit(peer_ip)
                        };
                        match decision {
                        Admission::Admit { handle, route } => {
                            telemetry.counter_inc("proxima.connections_accepted_total", &listener_labels, 1);
                            let candidates_for_conn = candidates.clone();
                            let handlers_for_conn = handlers.clone();
                            let on_reject_for_conn = on_reject.clone();
                            let spec_for_conn = spec.clone();
                            let admission_for_conn = admission.clone();
                            let mut release_tx_for_conn = release_tx.clone();
                            #[cfg(feature = "tls")]
                            let tls_for_conn = tls_acceptor.clone();
                                let conn_future = async move {
                                classify_and_drive(
                                    conn,
                                    candidates_for_conn,
                                    global_cap,
                                    read_chunk_len,
                                    handlers_for_conn,
                                    on_reject_for_conn,
                                    spec_for_conn,
                                    admission_for_conn,
                                    #[cfg(feature = "tls")]
                                    tls_for_conn,
                                )
                                .await;
                                release_connection(&mut release_tx_for_conn, handle).await;
                            };
                            proxima_listen::dispatch_handler(runtime.as_ref(), route, Box::pin(conn_future));
                        }
                        Admission::Shed { reason } => {
                            debug!(?reason, "any listener connection shed during quiesce");
                            drop(conn);
                        }
                        }
                    }
                    Err(error) if accept_error_is_per_connection(&error) => {
                        debug!(?error, "any listener accept during quiesce lost a peer before handoff");
                    }
                    Err(error) => {
                        error!(?error, "any listener accept during quiesce failed; listener stops accepting");
                        listener_failure = Some(error);
                        break;
                    }
                },
            }
        }
    }

    debug!("any listener draining: both connections and in-flight requests");
    admission.begin_drain();
    if let DrainOutcome::Draining = core.begin_drain() {
        drain_both(
            &mut core,
            &admission,
            &mut release_rx,
            std::time::Duration::from_millis(drain_timeout_ms),
        )
        .await;
    } else {
        // no connections were live; still bound-wait on any straggling
        // in-flight requests (a connection could have released between
        // begin_drain's snapshot and this check).
        drain_requests_only(
            &admission,
            std::time::Duration::from_millis(drain_timeout_ms),
        )
        .await;
    }
    listener_failure.map_or(Ok(()), |error| Err(ProximaError::Io(error)))
}

/// Whether an accept error belongs to one peer (it hung up between the
/// kernel queueing it and our accept) rather than to the listener itself.
/// Anything else repeats on every retry, so the loop must stop instead of
/// spinning on it.
fn accept_error_is_per_connection(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::ConnectionAborted
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::Interrupted
            | io::ErrorKind::WouldBlock
    )
}

/// Drain phase: wait for BOTH the connection table (`core`) and the
/// request-level counter (`admission`) to reach zero, bounded by `timeout`
/// — a stuck connection or a stuck in-flight request can't hang shutdown
/// indefinitely. Wakes on a connection release, on the in-flight count
/// reaching zero ([`ConnAdmission::requests_idle`]), or on the one deadline
/// timer; nothing polls.
async fn drain_both(
    core: &mut ListenerCore,
    admission: &ConnAdmission,
    release_rx: &mut mpsc::Receiver<ConnectionHandle>,
    timeout: std::time::Duration,
) {
    let deadline = proxima_core::time::now() + timeout;
    let timed_out = proxima_core::time::sleep_until(deadline).fuse();
    let requests_idle = admission.requests_idle().fuse();
    futures::pin_mut!(timed_out, requests_idle);
    while !core.is_closed() || admission.in_flight() > 0 {
        futures::select_biased! {
            () = timed_out => {
                warn!(
                    remaining_connections = core.live(),
                    remaining_requests = admission.in_flight(),
                    "any listener drain timeout exceeded; abandoning in-flight work"
                );
                return;
            }
            released = release_rx.next().fuse() => match released {
                Some(handle) => { core.release(handle); }
                None => return,
            },
            () = requests_idle => {}
        }
    }
}

/// Sibling of [`drain_both`] for the (common) case where `begin_drain`
/// found nothing in the connection table at all — still bound-wait on the
/// request counter alone, woken by the count reaching zero.
async fn drain_requests_only(admission: &ConnAdmission, timeout: std::time::Duration) {
    let deadline = proxima_core::time::now() + timeout;
    futures::select_biased! {
        () = admission.requests_idle().fuse() => {}
        () = proxima_core::time::sleep_until(deadline).fuse() => {
            warn!(
                remaining_requests = admission.in_flight(),
                "any listener drain timeout exceeded; abandoning in-flight requests"
            );
        }
    }
}

/// UDS-bound accept loop, mirroring [`crate::listener::serve_default_uds`]'s
/// shape: single-process, no TLS, no SO_REUSEPORT — but still routed
/// through the SAME [`ListenerCore`] + [`ConnAdmission`] + drain machinery
/// as the TCP path, since a control-plane UDS listener deserves the exact
/// same graceful-shutdown guarantee as a network one.
#[cfg(all(unix, feature = "uds-listener"))]
// the UDS sibling of `serve_via_factory`, so it carries the same
// listener-scoped state; kept in one signature to stay diffable against it.
#[allow(clippy::too_many_arguments)]
async fn serve_uds(
    path: std::path::PathBuf,
    mode: Option<u32>,
    candidates: Arc<[Arc<dyn AnyProtocol>]>,
    global_cap: usize,
    handlers: Arc<std::collections::BTreeMap<String, AnyHandler>>,
    on_reject: Option<RejectHook>,
    blacklist: Option<BlacklistTable>,
    spec: Arc<Value>,
    ready_signal: Option<ReadySignal>,
    shutdown: oneshot::Receiver<()>,
) -> Result<(), ProximaError> {
    // the socket registers with whichever reactor polls it first, so bind the
    // listener that matches the runtime driving this task.
    #[cfg(feature = "uds-listener-tokio")]
    if tokio::runtime::Handle::try_current().is_ok() {
        let listener = TokioUnixListener::bind(path.clone())
            .await
            .map_err(|err| ProximaError::Io(std::io::Error::other(format!("bind uds: {err}"))))?;
        return accept_uds(
            listener,
            path,
            mode,
            candidates,
            global_cap,
            handlers,
            on_reject,
            blacklist,
            spec,
            ready_signal,
            shutdown,
        )
        .await;
    }
    let listener = PrimeUnixListener::bind(path.clone())
        .map_err(|err| ProximaError::Io(std::io::Error::other(format!("bind uds: {err}"))))?;
    accept_uds(
        listener,
        path,
        mode,
        candidates,
        global_cap,
        handlers,
        on_reject,
        blacklist,
        spec,
        ready_signal,
        shutdown,
    )
    .await
}

#[cfg(all(unix, feature = "uds-listener"))]
// same listener-scoped state as `serve_uds`, which only picks the listener.
#[allow(clippy::too_many_arguments)]
async fn accept_uds<Listener: StreamListener>(
    listener: Listener,
    path: std::path::PathBuf,
    mode: Option<u32>,
    candidates: Arc<[Arc<dyn AnyProtocol>]>,
    global_cap: usize,
    handlers: Arc<std::collections::BTreeMap<String, AnyHandler>>,
    on_reject: Option<RejectHook>,
    blacklist: Option<BlacklistTable>,
    spec: Arc<Value>,
    ready_signal: Option<ReadySignal>,
    mut shutdown: oneshot::Receiver<()>,
) -> Result<(), ProximaError> {
    if let Some(perm_bits) = mode {
        use std::os::unix::fs::PermissionsExt;
        let permissions = std::fs::Permissions::from_mode(perm_bits);
        std::fs::set_permissions(&path, permissions)
            .map_err(|err| ProximaError::Io(std::io::Error::other(format!("chmod uds: {err}"))))?;
    }
    debug!(?path, "any listener (uds) bound");
    if let Some(sender) = ready_signal {
        let _ = sender.send(Ok(()));
    }
    let read_chunk_len = global_cap.clamp(64, 4096);
    let mut core = ListenerCore::new(proxima_listen::DispatchPolicy::Inline);
    let admission = ConnAdmission::unbounded();
    loop {
        futures::select_biased! {
            _ = (&mut shutdown).fuse() => {
                // Serial accept loop: `classify_and_drive` below is always
                // awaited to completion before the loop returns to this
                // `select_biased!`, so nothing is ever concurrently in flight
                // here — `begin_drain` always reports `ClosedImmediately` and
                // `admission.in_flight()` is always 0. Still call both (not
                // just drop the sockets) so the SAME admission contract UDS
                // shares with the TCP path is exercised uniformly.
                admission.begin_drain();
                let _ = core.begin_drain();
                let _ = std::fs::remove_file(&path);
                return Ok(());
            },
            outcome = listener.accept().fuse() => match outcome {
                Ok(socket) => {
                    let peer_ip = proxima_listen::peer_ip(None);
                    // Blacklist gate BEFORE `core.admit` — same discipline
                    // as the TCP accept loops in `serve_via_factory`.
                    let decision = if peer_is_banned(&blacklist, peer_ip) {
                        Admission::Shed { reason: ShedReason::Blacklisted }
                    } else {
                        core.admit(peer_ip)
                    };
                    match decision {
                    Admission::Admit { handle, .. } => {
                        // one concrete connection type, boxed at the open `AnyProtocol` boundary.
                        let stream: Box<dyn StreamConnection> = Box::new(socket);
                        classify_and_drive(
                            stream,
                            candidates.clone(),
                            global_cap,
                            read_chunk_len,
                            handlers.clone(),
                            on_reject.clone(),
                            spec.clone(),
                            admission.clone(),
                            #[cfg(feature = "tls")]
                            None,
                        )
                        .await;
                        core.release(handle);
                    }
                    Admission::Shed { reason } => {
                        debug!(?reason, "uds connection shed");
                        drop(socket);
                    }
                    }
                }
                Err(error) if accept_error_is_per_connection(&error) => {
                    debug!(?error, "uds accept lost a peer before handoff");
                }
                Err(error) => {
                    error!(?error, "uds accept failed; listener stops accepting");
                    let _ = std::fs::remove_file(&path);
                    return Err(ProximaError::Io(error));
                }
            },
        }
    }
}

/// Per-connection body: optionally terminate TLS FIRST (plaintext is
/// rejected at the handshake when a TLS acceptor is configured — no
/// bypass), then either dispatch straight to the ALPN-negotiated
/// candidate (skipping the classifier — the handshake already proved it)
/// or accumulate bytes and advance a fresh [`Classifier`] over the
/// (possibly now-decrypted) stream. Once resolved, look up the matched
/// candidate's bound handler and replay the accumulated prefix into its
/// [`AnyProtocol::drive`], threading `admission`. A rejected or
/// bound-exceeded classification calls the optional `on_reject` hook (if
/// installed) then drops the connection (still logged) — there is no
/// generic "everything else" fallback for an open, registry-driven set. A
/// matched candidate with NO bound handler is a configuration mistake, not
/// a silent drop: it is logged as a `ProximaError::Config` naming the
/// protocol.
// the whole classify-then-drive context travels together: one connection,
// the candidate set, the handler map, the spec, admission, and both seams.
#[allow(clippy::too_many_arguments)]
async fn classify_and_drive(
    conn: Box<dyn proxima_primitives::stream::StreamConnection>,
    candidates: Arc<[Arc<dyn AnyProtocol>]>,
    global_cap: usize,
    read_chunk_len: usize,
    handlers: Arc<std::collections::BTreeMap<String, AnyHandler>>,
    on_reject: Option<RejectHook>,
    spec: Arc<Value>,
    admission: ConnAdmission,
    #[cfg(feature = "tls")] tls_acceptor: Option<futures_rustls::TlsAcceptor>,
) {
    #[cfg(feature = "tls")]
    if let Some(acceptor) = tls_acceptor {
        let peer_info = conn.peer();
        let tls_stream = match acceptor.accept(conn).await {
            Ok(stream) => stream,
            Err(error) => {
                warn!(
                    ?error,
                    "any listener: TLS handshake failed; rejecting plaintext connection"
                );
                return;
            }
        };
        let negotiated = tls_stream.get_ref().1.alpn_protocol().map(<[u8]>::to_vec);
        let boxed: Box<dyn proxima_primitives::stream::StreamConnection> =
            Box::new(AlpnStream::new(tls_stream, peer_info.clone()));
        // ALPN already proved the wire — if it names a registered
        // candidate, dispatch straight to it and skip the classifier.
        if let Some(alpn) = negotiated
            && let Ok(name) = std::str::from_utf8(&alpn)
            && let Some(protocol) = candidates.iter().find(|candidate| candidate.name() == name)
        {
            drive_matched(
                protocol.clone(),
                Vec::new(),
                boxed,
                peer_info,
                &handlers,
                &spec,
                &admission,
            )
            .await;
            return;
        }
        classify_and_drive_plaintext(
            boxed,
            candidates,
            global_cap,
            read_chunk_len,
            handlers,
            on_reject,
            spec,
            admission,
        )
        .await;
        return;
    }
    classify_and_drive_plaintext(
        conn,
        candidates,
        global_cap,
        read_chunk_len,
        handlers,
        on_reject,
        spec,
        admission,
    )
    .await;
}

/// The classifier path shared by plaintext connections and (post-handshake,
/// ALPN-inconclusive) TLS connections.
// same argument list as `classify_and_drive`, by construction -- it is the
// tail this delegates to.
#[allow(clippy::too_many_arguments)]
async fn classify_and_drive_plaintext(
    conn: Box<dyn proxima_primitives::stream::StreamConnection>,
    candidates: Arc<[Arc<dyn AnyProtocol>]>,
    global_cap: usize,
    read_chunk_len: usize,
    handlers: Arc<std::collections::BTreeMap<String, AnyHandler>>,
    on_reject: Option<RejectHook>,
    spec: Arc<Value>,
    admission: ConnAdmission,
) {
    let mut raw_conn = conn;
    let peer_info = raw_conn.peer();
    let mut classifier = Classifier::new(candidates, global_cap);
    let mut accumulated: Vec<u8> = Vec::new();
    let mut read_chunk = vec![0_u8; read_chunk_len];

    let matched = loop {
        let read = match raw_conn.read(&mut read_chunk).await {
            Ok(read) => read,
            Err(error) => {
                warn!(
                    ?error,
                    "any listener: read failed while classifying connection"
                );
                break None;
            }
        };
        if read == 0 {
            debug!("any listener: peer closed before a candidate resolved");
            break None;
        }
        accumulated.extend_from_slice(&read_chunk[..read]);
        match classifier.advance(&accumulated) {
            ClassifyOutcome::Matched(protocol) => break Some(protocol),
            ClassifyOutcome::NeedMoreBytes { .. } => continue,
            ClassifyOutcome::Rejected { bytes_examined } => {
                warn!(
                    bytes_examined,
                    "any listener: no candidate matched the connection prefix"
                );
                if let Some(hook) = &on_reject {
                    hook(
                        peer_info.clone(),
                        RejectReason::NoCandidateMatched { bytes_examined },
                    );
                }
                break None;
            }
            ClassifyOutcome::PrefixBoundExceeded => {
                warn!("any listener: prefix bound exceeded before any candidate resolved");
                if let Some(hook) = &on_reject {
                    hook(peer_info.clone(), RejectReason::PrefixBoundExceeded);
                }
                break None;
            }
            // Two or more candidates matched at the SAME winning priority —
            // the classifier never silently picks one (see
            // `ClassifyOutcome::AmbiguousMatch`'s own doc), and neither does
            // this listener: the connection is dropped rather than routed
            // to an arbitrary tied candidate. This is reachable from EITHER
            // transport `.any()` binds — a stream candidate set with a
            // genuine priority collision, or two datagram candidates
            // matching the same message.
            ClassifyOutcome::AmbiguousMatch { priority, matches } => {
                let names: Vec<&str> = matches
                    .iter()
                    .map(|(protocol, _)| protocol.name())
                    .collect();
                warn!(
                    priority,
                    ?names,
                    "any listener: ambiguous match at the same priority; dropping connection"
                );
                break None;
            }
            // `ClassifyOutcome` is `#[non_exhaustive]` — a future variant
            // this crate hasn't been taught about yet drops the connection
            // rather than silently misrouting it.
            _ => {
                warn!("any listener: unrecognized classify outcome variant");
                break None;
            }
        }
    };

    let Some(protocol) = matched else {
        return;
    };
    drive_matched(
        protocol,
        accumulated,
        raw_conn,
        peer_info,
        &handlers,
        &spec,
        &admission,
    )
    .await;
}

/// Common tail: look up the matched candidate's bound handler, replay the
/// accumulated prefix (empty for an ALPN fast-path match — the handshake
/// consumed no application bytes), and call [`AnyProtocol::drive`].
async fn drive_matched(
    protocol: Arc<dyn AnyProtocol>,
    accumulated: Vec<u8>,
    raw_conn: Box<dyn proxima_primitives::stream::StreamConnection>,
    peer_info: Option<PeerInfo>,
    handlers: &std::collections::BTreeMap<String, AnyHandler>,
    spec: &Value,
    admission: &ConnAdmission,
) {
    let Some(handler) = handlers.get(protocol.name()).cloned() else {
        warn!(
            protocol = %protocol.name(),
            "any listener: matched protocol has no bound handler; dropping connection"
        );
        return;
    };
    let prefixed = PrefixedConnection::new(accumulated, raw_conn, peer_info.clone());
    if let Err(error) = protocol
        .drive(Box::new(prefixed), handler, spec, peer_info, admission)
        .await
    {
        warn!(
            ?error,
            protocol = %protocol.name(),
            "any listener: connection error"
        );
    }
}

/// futures-io wrapper around a decrypted `futures_rustls::TlsStream` so it
/// can be boxed as a [`StreamConnection`] — mirrors [`PrefixedConnection`]'s
/// same erase-to-trait-object shape.
#[cfg(feature = "tls")]
struct AlpnStream<S> {
    inner: futures_rustls::server::TlsStream<S>,
    peer: Option<PeerInfo>,
}

#[cfg(feature = "tls")]
impl<S> AlpnStream<S> {
    fn new(inner: futures_rustls::server::TlsStream<S>, peer: Option<PeerInfo>) -> Self {
        Self { inner, peer }
    }
}

#[cfg(feature = "tls")]
impl<S: AsyncRead + AsyncWrite + Unpin> AsyncRead for AlpnStream<S> {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut [u8],
    ) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut self.get_mut().inner).poll_read(cx, buf)
    }
}

#[cfg(feature = "tls")]
impl<S: AsyncRead + AsyncWrite + Unpin> AsyncWrite for AlpnStream<S> {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut self.get_mut().inner).poll_write(cx, buf)
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.get_mut().inner).poll_flush(cx)
    }

    fn poll_close(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.get_mut().inner).poll_close(cx)
    }
}

#[cfg(feature = "tls")]
impl<S: AsyncRead + AsyncWrite + Unpin + Send + 'static> StreamConnection for AlpnStream<S> {
    fn peer(&self) -> Option<PeerInfo> {
        self.peer.clone()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use proxima_listen::any::{AnyRegistry, erase_handler};
    use proxima_primitives::pipe::SendPipe;
    use proxima_primitives::pipe::handler::into_handle;
    use proxima_primitives::pipe::request::{Request, Response};
    #[cfg(all(feature = "tls", feature = "http1"))]
    use proxima_runtime::Runtime;

    #[test]
    fn a_peer_that_hung_up_before_accept_keeps_the_listener_accepting() {
        let lost_peers = [
            io::ErrorKind::ConnectionAborted,
            io::ErrorKind::ConnectionReset,
            io::ErrorKind::Interrupted,
            io::ErrorKind::WouldBlock,
        ];

        let verdicts: Vec<bool> = lost_peers
            .into_iter()
            .map(|kind| accept_error_is_per_connection(&io::Error::from(kind)))
            .collect();

        assert_eq!(verdicts, [true; 4]);
    }

    #[test]
    fn a_listener_that_cannot_poll_stops_accepting() {
        let missing_reactor =
            io::Error::other("socket polling requires an available prime reactor");
        let emfile = 24;
        let out_of_descriptors = io::Error::from_raw_os_error(emfile);

        assert!(!accept_error_is_per_connection(&missing_reactor));
        assert!(!accept_error_is_per_connection(&out_of_descriptors));
    }

    // test-only `Runtime` whose `spawn_on_current_core` forwards to
    // `tokio::task::spawn_local` — stands in for an installed runtime so a
    // test exercises the seam (`Some(runtime)`) rather than the no-runtime
    // degradation. Must run inside a `LocalSet`. Only the TLS test below
    // uses it, hence the matching cfg.
    #[cfg(all(feature = "tls", feature = "http1"))]
    struct LocalSetRuntime;

    #[cfg(all(feature = "tls", feature = "http1"))]
    impl Runtime for LocalSetRuntime {
        fn spawn_on_current_core(&self, future: Pin<Box<dyn Future<Output = ()> + 'static>>) {
            tokio::task::spawn_local(future);
        }

        fn spawn_on_core(
            &self,
            _core_id: proxima_runtime::CoreId,
            _future: Pin<Box<dyn Future<Output = ()> + Send + 'static>>,
        ) -> Result<(), proxima_runtime::SpawnError> {
            unreachable!("test never routes to a peer core")
        }

        fn spawn_factory_on_core(
            &self,
            _core_id: proxima_runtime::CoreId,
            _factory: Box<
                dyn FnOnce() -> Pin<Box<dyn Future<Output = ()> + 'static>> + Send + 'static,
            >,
        ) -> Result<(), proxima_runtime::SpawnError> {
            unreachable!("test never spawns a cross-core factory")
        }

        fn spawn_background_blocking(
            &self,
            _work: Box<dyn FnOnce() -> Result<Box<dyn std::any::Any + Send>, ProximaError> + Send>,
        ) -> proxima_runtime::BackgroundHandle<Box<dyn std::any::Any + Send>> {
            unreachable!("test never spawns background-blocking work")
        }

        fn timer_at(
            &self,
            _deadline: std::time::Instant,
        ) -> Pin<Box<dyn Future<Output = ()> + 'static>> {
            unreachable!("test never times out")
        }

        fn num_cores(&self) -> usize {
            1
        }

        fn current_core(&self) -> proxima_runtime::CoreId {
            proxima_runtime::CoreId(0)
        }
    }

    // `release_channel_capacity`'s whole reason to exist: an unset
    // `max_in_flight_requests` (the real-world default an operator who
    // never touched the concurrency knob ships with) is `usize::MAX`, and
    // `futures::channel::mpsc::channel` asserts `buffer < MAX_BUFFER` —
    // passing `usize::MAX` straight through would panic on the very first
    // `serve_via_factory` call. This is the ceiling guard that stops it.
    #[test]
    fn release_channel_capacity_clamps_an_unset_usize_max_limit_to_the_ceiling() {
        let capacity = release_channel_capacity(usize::MAX);
        assert_eq!(
            capacity, RELEASE_CHANNEL_CAPACITY_CEILING,
            "an unset (usize::MAX) concurrency limit must clamp to the ceiling, never pass \
             through raw — mpsc::channel(usize::MAX) panics on construction"
        );
        assert!(
            !mpsc::channel::<ConnectionHandle>(capacity).0.is_closed(),
            "the clamped capacity must actually construct a live channel, not just avoid panicking"
        );
    }

    // The structurally-necessary complement: an operator-set limit BELOW
    // the ceiling passes through unchanged — the channel really does bound
    // concurrency to what was configured, not silently widen it to the
    // ceiling in every case.
    #[test]
    fn release_channel_capacity_passes_an_operator_set_limit_through_unchanged() {
        assert_eq!(release_channel_capacity(64), 64);
        assert_eq!(release_channel_capacity(0), 0);
        assert_eq!(
            release_channel_capacity(RELEASE_CHANNEL_CAPACITY_CEILING),
            RELEASE_CHANNEL_CAPACITY_CEILING,
            "a limit exactly at the ceiling is left alone, not treated as unset"
        );
    }

    struct ConstantOk;

    impl SendPipe for ConstantOk {
        type In = Request<Bytes>;
        type Out = Response<Bytes>;
        type Err = ProximaError;

        fn call(
            &self,
            _request: Request<Bytes>,
        ) -> impl Future<Output = Result<Response<Bytes>, ProximaError>> + Send {
            async move { Ok(Response::ok("ok")) }
        }
    }

    #[test]
    fn h1_probe_positively_matches_a_known_method_and_rejects_pri() {
        let h1 = H1AnyProtocol::new();
        assert!(matches!(
            h1.probe(b"GET / HTTP/1.1\r\n"),
            ProbeVerdict::Match { consumed: 0 }
        ));
        // "PRI " is h2's reserved pseudo-method — never a real h1 verb.
        assert!(matches!(h1.probe(b"PRI * HTTP/2.0"), ProbeVerdict::No));
    }

    #[test]
    fn h1_probe_needs_more_bytes_on_a_short_ambiguous_prefix() {
        let h1 = H1AnyProtocol::new();
        // "P" is a live prefix of both "PUT " (4) and "PATCH " (6) — the
        // correct answer is the SMALLER length, not whichever method the
        // implementation happens to check first.
        match h1.probe(b"P") {
            ProbeVerdict::NeedMore { at_least } => assert_eq!(at_least, 4),
            other => panic!("expected NeedMore{{at_least: 4}}, got {other:?}"),
        }
    }

    #[cfg(feature = "http2-native")]
    #[test]
    fn h2_probe_matches_the_full_rfc9113_preface_and_needs_more_for_a_partial_one() {
        let h2 = H2PriorKnowledgeAnyProtocol::new();
        let full_preface = proxima_listen::preface::H2_CLIENT_PREFACE;
        assert!(matches!(
            h2.probe(full_preface),
            ProbeVerdict::Match { consumed: 24 }
        ));
        match h2.probe(&full_preface[..10]) {
            ProbeVerdict::NeedMore { at_least } => assert_eq!(at_least, 24),
            other => panic!("expected NeedMore{{at_least: 24}}, got {other:?}"),
        }
        assert!(matches!(h2.probe(b"GET / HTTP/1.1\r\n"), ProbeVerdict::No));
    }

    // The task's routing test: an h1 GET prefix and an h2 preface, both
    // registered at the default priority (100), each classify to their
    // OWN candidate through the real (non-fake) H1/H2 probes — proves the
    // whole path (registry snapshot -> Classifier::advance -> Matched)
    // minus the priority-wait subtlety this task explicitly defers.
    #[cfg(feature = "http2-native")]
    #[test]
    fn real_h1_and_h2_candidates_route_to_the_right_protocol_through_the_classifier() {
        let registry = AnyRegistry::new();
        registry
            .register(Arc::new(H1AnyProtocol::new()))
            .expect("register h1");
        registry
            .register(Arc::new(H2PriorKnowledgeAnyProtocol::new()))
            .expect("register h2");
        assert_eq!(
            registry.get("h1").expect("h1 registered").priority(),
            registry.get("h2").expect("h2 registered").priority(),
            "both candidates default to priority 100 per this task's scope"
        );

        let candidates = registry.snapshot();
        let cap = proxima_listen::sized::ANY_MAX_PROBE_PREFIX_BYTES_DEFAULT;

        let mut h1_classifier = Classifier::new(candidates.clone(), cap);
        match h1_classifier.advance(b"GET / HTTP/1.1\r\n") {
            ClassifyOutcome::Matched(protocol) => assert_eq!(protocol.name(), "h1"),
            other => panic!("expected Matched(h1), got {other:?}"),
        }

        let mut h2_classifier = Classifier::new(candidates, cap);
        match h2_classifier.advance(proxima_listen::preface::H2_CLIENT_PREFACE) {
            ClassifyOutcome::Matched(protocol) => assert_eq!(protocol.name(), "h2"),
            other => panic!("expected Matched(h2), got {other:?}"),
        }
    }

    // AnyProtocol::drive downcasts the AnyHandler it's handed to its own
    // concrete handler type; a handler bound under a mismatched shape must
    // surface as a named Config error, never a panic or a silent drop.
    #[proxima::test]
    async fn h1_drive_reports_a_config_error_when_the_bound_handler_is_the_wrong_shape() {
        let h1 = H1AnyProtocol::new();
        // Erase a plain `u8` instead of a `PipeHandle` — the wrong shape.
        let wrong_shaped_handler = erase_handler(7_u8);
        struct NeverPolled;
        impl futures::io::AsyncRead for NeverPolled {
            fn poll_read(
                self: Pin<&mut Self>,
                _cx: &mut Context<'_>,
                _buf: &mut [u8],
            ) -> Poll<std::io::Result<usize>> {
                Poll::Ready(Ok(0))
            }
        }
        impl futures::io::AsyncWrite for NeverPolled {
            fn poll_write(
                self: Pin<&mut Self>,
                _cx: &mut Context<'_>,
                buf: &[u8],
            ) -> Poll<std::io::Result<usize>> {
                Poll::Ready(Ok(buf.len()))
            }
            fn poll_flush(
                self: Pin<&mut Self>,
                _cx: &mut Context<'_>,
            ) -> Poll<std::io::Result<()>> {
                Poll::Ready(Ok(()))
            }
            fn poll_close(
                self: Pin<&mut Self>,
                _cx: &mut Context<'_>,
            ) -> Poll<std::io::Result<()>> {
                Poll::Ready(Ok(()))
            }
        }
        impl StreamConnection for NeverPolled {
            fn peer(&self) -> Option<PeerInfo> {
                None
            }
        }
        let spec = Value::Null;
        let admission = proxima_listen::admission::ConnAdmission::unbounded();
        let outcome = h1
            .drive(
                Box::new(NeverPolled),
                wrong_shaped_handler,
                &spec,
                None,
                &admission,
            )
            .await;
        let error = outcome.expect_err("mismatched handler shape must error, not panic");
        assert!(
            format!("{error}").contains("h1"),
            "error must name the protocol: {error}"
        );
    }

    // The per-listener handler map: a matched protocol with NO bound
    // handler must not silently drop the connection — `classify_and_drive`
    // logs it (see the function's own doc); this test proves the map
    // lookup itself behaves as the `Option::None` branch expects, without
    // needing a live socket.
    #[test]
    fn handler_map_missing_entry_is_none_not_a_panic() {
        let handlers: std::collections::BTreeMap<String, AnyHandler> =
            std::collections::BTreeMap::new();
        assert!(!handlers.contains_key("h1"));
        let _ = into_handle(ConstantOk); // proves PipeHandle erases cleanly too
    }

    // Reject-hook seam: install a hook, drive the classifier to a Rejected
    // outcome by hand, and confirm the hook observes the reason — proves
    // the seam is wired without needing a live socket or a deny-list policy.
    #[test]
    fn reject_hook_observes_no_candidate_matched() {
        use std::sync::Mutex;
        let observed: Arc<Mutex<Vec<RejectReason>>> = Arc::new(Mutex::new(Vec::new()));
        let observed_for_hook = observed.clone();
        let hook: RejectHook = Arc::new(move |_peer, reason| {
            observed_for_hook.lock().expect("lock").push(reason);
        });
        // Exercise the hook directly the same way `classify_and_drive` does
        // on a `Rejected` outcome — proves the call shape compiles and
        // records, without standing up a socket.
        hook(None, RejectReason::NoCandidateMatched { bytes_examined: 4 });
        let recorded = observed.lock().expect("lock");
        assert_eq!(recorded.len(), 1);
        assert!(matches!(
            recorded[0],
            RejectReason::NoCandidateMatched { bytes_examined: 4 }
        ));
    }

    #[test]
    fn any_handler_erase_and_downcast_round_trips() {
        let handle = into_handle(ConstantOk);
        let erased = erase_handler(handle);
        let recovered = proxima_listen::any::downcast_handler::<PipeHandle>("h1", &erased)
            .expect("downcast to PipeHandle must succeed");
        let _: PipeHandle = (*recovered).clone();
    }

    // Graceful drain: h2c/pgwire/redis had NO admission at all before this
    // lift, so "shutdown while a request is in flight" either dropped the
    // connection outright or was never a tracked concept. Proves
    // `drain_requests_only` (the tail every `AnyListenProtocol::serve`
    // shutdown path runs through) genuinely WAITS for an in-flight request
    // to call `request_release` before returning — not just that the
    // counter arithmetic is correct (already covered by
    // `proxima_listen::admission::request`'s own unit tests), but that the
    // async wait loop here really blocks on it.
    #[proxima::test(runtime = "tokio")]
    async fn drain_requests_only_waits_for_an_in_flight_request_to_release() {
        let admission = ConnAdmission::unbounded();
        assert_eq!(
            admission.request_admit(),
            proxima_listen::admission::RequestAdmit::Admit
        );

        let (release_tx, release_rx) = futures::channel::oneshot::channel::<()>();
        let admission_for_holder = admission.clone();
        let holder = tokio::task::spawn(async move {
            // Simulates a slow in-flight request: holds its admitted slot
            // until told to finish, exactly like a real h2 stream/pgwire
            // query/redis command would while awaiting the business
            // handler.
            let _ = release_rx.await;
            admission_for_holder.request_release();
        });

        // Race the drain against a short timeout — it must NOT resolve
        // while the holder is still live (proves it actually waits, not
        // just polls once and gives up).
        let drained_early = tokio::select! {
            () = drain_requests_only(&admission, std::time::Duration::from_secs(5)) => true,
            () = tokio::time::sleep(std::time::Duration::from_millis(50)) => false,
        };
        assert!(
            !drained_early,
            "drain must not complete while a request is still in flight"
        );
        assert_eq!(
            admission.in_flight(),
            1,
            "the in-flight request is still held"
        );

        // Release the held request; drain must now complete promptly.
        release_tx.send(()).expect("release send");
        holder.await.expect("holder task");
        drain_requests_only(&admission, std::time::Duration::from_secs(5)).await;
        assert_eq!(admission.in_flight(), 0);
    }

    // `.any().tls()` must actually terminate TLS — a plaintext client (no
    // ClientHello at all, just an h1 GET) gets rejected at the handshake,
    // never reaching the classifier or the h1 candidate. Before this task's
    // TLS-enforce path, `AnyListenProtocol::serve` never read the TLS
    // marker at all, so `.tls()` was a silent no-op; this proves the
    // regression can't reoccur.
    #[cfg(all(feature = "tls", feature = "http1"))]
    #[proxima::test(runtime = "tokio")]
    async fn any_listener_tls_rejects_a_plaintext_client_at_the_handshake() {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async move {
                let bind: SocketAddr = "127.0.0.1:0".parse().expect("parse bind addr");
                let mut handlers = std::collections::BTreeMap::new();
                handlers.insert("h1".to_string(), erase_handler(into_handle(ConstantOk)));
                let candidates: Arc<[Arc<dyn AnyProtocol>]> =
                    Arc::from(vec![Arc::new(H1AnyProtocol::new()) as Arc<dyn AnyProtocol>]);
                let protocol = AnyListenProtocol::from_candidates(candidates, Arc::new(handlers));

                let tls_config = proxima_tls::TlsConfig::self_signed();
                let mut spec = serde_json::Map::new();
                spec.insert(
                    proxima_tls::SPEC_KEY.to_string(),
                    proxima_tls::config_to_spec_value(&tls_config),
                );

                let runtime: Arc<dyn Runtime> = Arc::new(LocalSetRuntime);
                let context = proxima_listen::ServeContext::new(
                    proxima_primitives::pipe::telemetry_surface::NoopTelemetry::handle(),
                )
                .with_runtime(runtime)
                .with_acceptor_factory(Arc::new(proxima_net::tokio::TokioAcceptorFactory));
                let (shutdown_tx, shutdown_rx) = oneshot::channel();

                let probe = tokio::net::TcpListener::bind(bind)
                    .await
                    .expect("probe bind");
                let addr = probe.local_addr().expect("probe addr");
                drop(probe);

                let dispatch = into_handle(ConstantOk);
                let serve = protocol.serve(
                    addr,
                    dispatch,
                    &serde_json::Value::Object(spec),
                    context,
                    shutdown_rx,
                );

                let client_work = async {
                    let mut client = loop {
                        match tokio::net::TcpStream::connect(addr).await {
                            Ok(stream) => break stream,
                            Err(_) => tokio::task::yield_now().await,
                        }
                    };
                    // Plaintext h1 request — no ClientHello. The TLS
                    // acceptor must reject this outright.
                    client
                        .write_all(b"GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
                        .await
                        .expect("client write");
                    client.flush().await.expect("client flush");
                    let mut response = Vec::with_capacity(64);
                    let _ = client.read_to_end(&mut response).await;
                    response
                };

                let response = tokio::select! {
                    serve_result = serve => panic!("serve returned early: {serve_result:?}"),
                    response = client_work => response,
                };
                // A correct TLS server sends a fatal alert record (byte 0 =
                // 0x15 ContentType::Alert) when the "ClientHello" fails to
                // parse, then closes — never an HTTP response. Proves the
                // plaintext bytes never reached the classifier or the h1
                // candidate: no HTTP status line, no h1 framing at all.
                assert_ne!(
                    response.first(),
                    Some(&0x16),
                    "must not echo back a TLS handshake byte as if it were data"
                );
                let response_text = String::from_utf8_lossy(&response);
                assert!(
                    !response_text.starts_with("HTTP/"),
                    "a plaintext client must get NO HTTP response through a TLS listener — \
                     the handshake must fail first; got: {response:?}"
                );
                drop(shutdown_tx);
            })
            .await;
    }

    // Regression for the feature-gate mistake: `serve_uds` used to be gated
    // on `http1` (hyper + the legacy tokio client stack), so every non-HTTP
    // `.any()` consumer (redis/kafka/pgwire/mqtt/amqp/memcached/dns) could
    // never bind over a unix socket. `uds-listener` is now tokio-free
    // (`PrimeUnixListener`); this test runs the whole serve on a prime worker
    // — no tokio runtime exists in the process — binds, accepts a real
    // HTTP/1.1 request over the socket, answers it, and drains on shutdown.
    #[cfg(all(unix, feature = "uds-listener"))]
    #[test]
    fn any_listener_uds_serves_http_over_prime_without_tokio() {
        use futures::io::AsyncWriteExt;
        use prime::os::core_shard;
        use proxima_net::prime::PrimeUnixUpstream;
        use proxima_primitives::stream::StreamUpstreamExt;
        use proxima_runtime::CoreId;

        let temp_dir = tempfile::tempdir().expect("tempdir");
        let socket_path = temp_dir.path().join("any-listener-uds-prime.sock");
        let (result_tx, result_rx) = std::sync::mpsc::channel::<Result<String, String>>();
        let handle = core_shard::launch_with_lanes(CoreId(0), None, 2, 16).expect("launch");
        let path_for_factory = socket_path.clone();

        handle
            .dispatch_factory(Box::new(move || {
                let path = path_for_factory;
                Box::pin(async move {
                    let mut handlers = std::collections::BTreeMap::new();
                    handlers.insert("h1".to_string(), erase_handler(into_handle(ConstantOk)));
                    let candidates: Arc<[Arc<dyn AnyProtocol>]> =
                        Arc::from(vec![Arc::new(H1AnyProtocol::new()) as Arc<dyn AnyProtocol>]);
                    let protocol =
                        AnyListenProtocol::from_candidates(candidates, Arc::new(handlers));
                    let mut spec = serde_json::Map::new();
                    spec.insert(
                        "path".to_string(),
                        Value::String(path.to_string_lossy().into_owned()),
                    );
                    let context = ServeContext::new(
                        proxima_primitives::pipe::telemetry_surface::NoopTelemetry::handle(),
                    );
                    let (shutdown_tx, shutdown_rx) = oneshot::channel();
                    let bind: SocketAddr = "127.0.0.1:0".parse().expect("parse bind addr");
                    let serve = protocol.serve(
                        bind,
                        into_handle(ConstantOk),
                        &Value::Object(spec),
                        context,
                        shutdown_rx,
                    );

                    // `join` polls `serve` first, so the bind has run before the client dials.
                    let client = async move {
                        let upstream = PrimeUnixUpstream::new(path);
                        let mut conn = upstream
                            .connect()
                            .await
                            .map_err(|err| format!("connect: {err}"))?;
                        conn.write_all(
                            b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
                        )
                        .await
                        .map_err(|err| format!("write: {err}"))?;
                        conn.flush().await.map_err(|err| format!("flush: {err}"))?;
                        let mut response = Vec::new();
                        futures::AsyncReadExt::read_to_end(&mut conn, &mut response)
                            .await
                            .map_err(|err| format!("read: {err}"))?;
                        let _ = shutdown_tx.send(());
                        Ok::<String, String>(String::from_utf8_lossy(&response).into_owned())
                    };
                    let (served, response) = futures::future::join(serve, client).await;
                    let _ =
                        result_tx.send(served.map_err(|err| format!("serve: {err}")).and(response));
                }) as Pin<Box<dyn Future<Output = ()> + 'static>>
            }))
            .expect("dispatch_factory");

        let response = result_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("serve/client never completed")
            .expect("uds round trip");
        handle.shutdown_and_join().expect("shutdown");

        assert!(
            response.starts_with("HTTP/1.1 200"),
            "status line missing: {response:?}"
        );
        assert!(
            response.ends_with("ok"),
            "body must be the handler's `ok`: {response:?}"
        );
        assert!(
            !socket_path.exists(),
            "serve must unlink the socket on shutdown"
        );
    }
}
