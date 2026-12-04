# proxima vs pingora

Counterpart: the same native h1 and h2 stack as proxima-vs-hyper
(`proxima-http/src/http2/server.rs:124`, `proxima-http/src/http1/serve.rs:202`),
used as an h2 edge and reverse proxy. Incumbent: pingora-core 0.8.1
(`./Cargo.lock:3722-3723`), read from
`<cargo registry src>/index.crates.io-1949cf8c6b5b557f/pingora-core-0.8.1/`
(cited below as `pingora-core-0.8.1/`).
pingora-core is a root dev-dependency only (`./Cargo.toml:455`, workspace pin
`:203`, with `pingora-http` at `:456`, `:204`).

What the benches compare is narrower than a proxy: the pingora arm is
`pingora_core::protocols::http::v2::server::HttpSession` serving a fixed 200
(`benches/http/h2_vs_pingora.rs:164-220`). `pingora-proxy` is not a dependency
and no bench forwards to an upstream. Every row below is server session cost, not proxy cost. The h1 arm is `pingora::HttpSession` over loopback (`benches/http/h1_vs_pingora.rs:243`).

Status: the Measured table below is filled from the linux run of commit 930bb0fcb18 (i7-9700K 8 cores, Linux 7.3.5-zen1, 2026-12-03 to 2026-12-04). A cell reads `not a latency` where the criterion estimate is a percentile divided by the iteration count.

## Use it

One job people use pingora for: a reverse proxy or gateway in front of an origin. Read this section knowing what the incumbent side cannot show: pingora-core's own docs point to `pingora-proxy` for reverse proxies (`pingora-core-0.8.1/src/lib.rs:35`), and `pingora-proxy` is not in the registry copy, so there is no pingora proxy snippet at the locked version. The only pingora code shown is the server skeleton that pingora-core's own example runs.

How to read the blocks. Proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation is stripped and `// ...` marks lines left out, nothing else is changed. No cargo ran for this page, so none of the commands below was run here; each is the file's documented command, or one built from the `required-features` of its `[[example]]` entry. The three examples' own docs say a bare `cargo run --example <name>`, but their `required-features` include `http1-native` (`./Cargo.toml:1995,2000,2005`), which is not in `default` (`./Cargo.toml:531-553`); the gateway tutorial gives `--features http1-native` (`docs/tutorials/build-an-api-gateway.md:6`), so that is used below.

### A reverse proxy in front of an origin

pingora-core: build a `Server`, add services, run. What a service does with a request is the part that lives in `pingora-proxy`.

```rust
let opt = Opt::parse_args();
let mut server = Server::new(Some(opt)).unwrap();

// ...
let bootstrap_handle = server.bootstrap_as_a_service();

// ...
let service_handle = server.add_service(MyService);

// ...
service_handle.add_dependency(&bootstrap_handle);

// ...
server.run_forever();
```

Source: `server` (`pingora-core-0.8.1/examples/bootstrap_as_a_service.rs:85-101`). Run: `cargo run --example bootstrap_as_a_service --package pingora-core` (`pingora-core-0.8.1/examples/bootstrap_as_a_service.rs:36`).

proxima: a reverse proxy is one pipe whose body hands the inbound request to a `Client` bound to the origin. `Client` is itself a `SendPipe`, so there is no proxy type to learn (`examples/proxy/main.rs:1-5`).

```rust
struct ProxyPipe {
    client: Client,
}

#[piped(send)]
impl ProxyPipe {
    async fn call(&self, request: Request<Bytes>) -> Result<Response<Bytes>, ProximaError> {
        let client = self.client.clone();
        SendPipe::call(&client, request).await
    }
}
```

Mount it behind a listener; the origin address is the whole config:

```rust
let client = Client::http(format!("http://{origin_bind}"))?;
let proxy_app = App::builder()
    .with_defaults()?
    .build()?
    .with_runtime(Arc::new(PrimeRuntime::new(1)?))
    .with_acceptor_factory(Arc::new(proxima_net::prime::PrimeAcceptorFactory));
let proxy_pipe: PipeHandle = into_handle(ProxyPipe { client });
proxy_app.mount("/", proxy_pipe)?;

let proxy_listener = proxy_app.build_listener(ListenerSpec::http(proxy_bind))?;
```

Source: `ProxyPipe` (`examples/proxy/main.rs:53-63`) and `client` (`examples/proxy/main.rs:94-103`). Run: `cargo run --example proxy --features http1-native` (`examples/proxy/main.rs:8`; `required-features` at `./Cargo.toml:1995`). The example sends one request through the proxy and asserts the origin's status, header and body come back unchanged (`examples/proxy/main.rs:109-122`). The `.with_runtime(..)` and `.with_acceptor_factory(..)` lines exist so each of the two apps in the example gets its own runtime; the file's comment says why (`examples/proxy/main.rs:65-73`). A single-app service skips them: `examples/hello/main.rs:48` is `App::new()?`.

The gateway is that forward pipe with policy pipes composed in front: path routing to one of two upstreams, then a bearer-token check wrapped around the router.

```rust
let routed = RoutingPipe::new("gateway-router")
    .route("/api/{*rest}", api_forward)
    .fallback(web_forward);

// ...
let gateway_pipe = Auth {
    inner: into_handle(routed),
    header: "authorization".to_string(),
    allow: BTreeSet::from([VALID_TOKEN.to_string()]),
    realm: Arc::from(b"gateway".as_slice()),
    on_unauthorized_status: 401,
    strip_prefix: Some("Bearer ".to_string()),
};
```

```rust
gateway_app.mount("/{*rest}", into_handle(gateway_pipe))?;
// ...
let gateway_listener = gateway_app.build_listener(ListenerSpec::http(gateway_bind))?;
```

Source: `routed` (`examples/gateway/main.rs:103-116`) and `gateway_app` (`examples/gateway/main.rs:128-130`). Run: `cargo run --example gateway --features http1-native` (`docs/tutorials/build-an-api-gateway.md:131`; `required-features` at `./Cargo.toml:2000`). `api_forward` and `web_forward` are each a `RateLimit` around a forward pipe, so a request over budget gets a 429 before it reaches the origin (`examples/gateway/main.rs:77-99`; the walk-through is `docs/tutorials/build-an-api-gateway.md`).

Load balancing across several origins is the same forward, aimed at whichever `Client` a selection picks:

```rust
fn select_backend(&self) -> Option<Client> {
    let backend_count = self.backends.len();
    for _ in 0..backend_count {
        let index = self.cursor.fetch_add(1, Ordering::SeqCst) % backend_count;
        let backend = &self.backends[index];
        if backend.healthy {
            return Some(backend.client.clone());
        }
    }
    None
}
```

Source: `select_backend` (`examples/load-balance/main.rs:92-102`). Run: `cargo run --example load-balance --features http1-native` (`examples/load-balance/main.rs:10`; `./Cargo.toml:2005`). The example hand-rolls its round robin over a `Vec`; it does not use the `RoundRobin` and `LeastConn` types in `proxima-patterns` named in the answer table below.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima::Connection (loopback)` (`benches/http/h1_vs_pingora.rs:229`) / `pingora::HttpSession (loopback)` (`benches/http/h1_vs_pingora.rs:243`) | one h1 GET over loopback TCP, fixed response from the server itself | 50.78 µs (49.89 µs to 52.08 µs) | 61.28 µs (57.31 µs to 65.74 µs) | 0.83 (lower is better) | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median shown with min to max, 100 criterion samples each |
| `proxima::serve_h2_connection (native, warm)` (`benches/http/h2_vs_pingora.rs:277`) / `pingora::http::v2::HttpSession (warm)` (`benches/http/h2_vs_pingora.rs:295`) | one warm h2 GET on one stream, fixed response | 39.7 µs (31.3 µs to 51.89 µs) | 40.29 µs (31.26 µs to 44.12 µs) | 0.99 (lower is better) | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median shown with min to max, 100 criterion samples each |
| `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) / `pingora` (`benches/http/h1_tail_vs_incumbents.rs:300`), concurrency 1, p50 | one minimal h1 GET over loopback TCP, keep-alive, client-observed latency | 7.05 us | 12.94 us | 0.54 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 398437 / 222451, 3 s window |
| `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) / `pingora` (`benches/http/h1_tail_vs_incumbents.rs:300`), concurrency 10, p50 | one minimal h1 GET over loopback TCP, keep-alive, client-observed latency | 35.33 us | 64.45 us | 0.55 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 841589 / 463059, 3 s window |
| `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) / `pingora` (`benches/http/h1_tail_vs_incumbents.rs:300`), concurrency 100, p50 | one minimal h1 GET over loopback TCP, keep-alive, client-observed latency | 351.49 us | 627.20 us | 0.56 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 838099 / 476113, 3 s window |
| `proxima_native` (`benches/http/h2_tail_vs_incumbents.rs:287`) / `pingora` (`benches/http/h2_tail_vs_incumbents.rs:285`), concurrency 1, p50 | one minimal h2 GET, warm client, client-observed latency | 12.00 us | 15.40 us | 0.78 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 244190 / 191392, 3 s window |
| `proxima_native` (`benches/http/h2_tail_vs_incumbents.rs:287`) / `pingora` (`benches/http/h2_tail_vs_incumbents.rs:285`), concurrency 10, p50 | one minimal h2 GET, warm client, client-observed latency | 56.29 us | 61.47 us | 0.92 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 522152 / 489452, 3 s window |
| `proxima_native` (`benches/http/h2_tail_vs_incumbents.rs:287`) / `pingora` (`benches/http/h2_tail_vs_incumbents.rs:285`), concurrency 100, p50 | one minimal h2 GET, warm client, client-observed latency | 459.01 us | 431.36 us | 1.06 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 657096 / 672964, 3 s window |
| `proxima_native_default_tokio/streams=1` (`benches/http/h2_tail_scaling.rs:338`) / `pingora_default_tokio/streams=1` (`benches/http/h2_tail_scaling.rs:365`) | 1 concurrent h2 streams on one connection, time per round | 32.55 µs | 36.76 µs | 0.89 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `proxima_native_default_tokio/streams=10` (`benches/http/h2_tail_scaling.rs:338`) / `pingora_default_tokio/streams=10` (`benches/http/h2_tail_scaling.rs:365`) | 10 concurrent h2 streams on one connection, time per round | 82.09 µs | 106.5 µs | 0.77 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `proxima_native_default_tokio/streams=100` (`benches/http/h2_tail_scaling.rs:338`) / `pingora_default_tokio/streams=100` (`benches/http/h2_tail_scaling.rs:365`) | 100 concurrent h2 streams on one connection, time per round | 533.2 µs | 637.8 µs | 0.84 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `proxima_on_prime` (`benches/h2_runtime_swap.rs:498`) / `pingora` (`benches/h2_runtime_swap.rs:454`); proxima on the prime runtime, pingora on tokio | one h2 request in the 5-way load group | 33.23 µs | 42.74 µs | 0.78 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |

Neither arm proxies. The pingora arm is `pingora_core`'s h2 `HttpSession` (and h1 `HttpSession`) serving a fixed 200 (`benches/http/h2_vs_pingora.rs:164-220`), not `pingora-proxy`; the proxima arm serves a fixed 200 too. They time the server half of the job, not `ProxyPipe`, routing or load balancing. The `h2_tail_multi_conn` criterion estimates are left out for the reason given on the hyper page.

What proxima adds or lacks for this job:

- Adds: policy is composition, not a callback phase. `Auth`, `RoutingPipe` and `RateLimit` are ordinary pipes stacked outside-in (`examples/gateway/main.rs:1-12`), so a rejected request never reaches the next one, and each is testable alone.
- Adds: the same `Client` that forwards also reaches non-HTTP upstreams (`examples/protocol_fleet.rs:184,238,302,358`). An https origin goes through `Client::builder().https(..).tls_client(..)`, shown on the proxima-vs-reqwest page.
- Cargo features: the listener side is `http1-native` (`./Cargo.toml:617`) and, for h2 at the edge, `http2` (`./Cargo.toml:619`); the outbound h1 client is `http-prime-deps` (`./Cargo.toml:649`, in `default`). pingora-core picks its TLS library with `openssl`, `boringssl`, `rustls` or `s2n` (`pingora-core-0.8.1/Cargo.toml:43-67`); proxima uses rustls through `proxima-tls`.
- Lacks, as examples: none of the three examples above proxies to an `https://` origin or is hit by an h2 client; all three dial `http://127.0.0.1` origins. Missing examples: a proxy whose `Client` is built with `.https(..)` and `.tls_client(..)`; a proxy mounted behind `.any()` that is hit by an h2 client.
- Lacks: everything in "What pingora provides that proxima does not" below: no equivalent found for zero-downtime upgrade, and no response compression in an HTTP path.
- Lacks: active health checks. The load-balance example's `healthy` flag is a field the example sets by hand (`examples/load-balance/main.rs:63-69`), not a probe.
- Not compared: pingora-proxy's request and response phases, caching and retry. The crate is not in the registry here, so none of it was read.

## Answer table

One row per question. "upstream docs, not verified here" means the incumbent cell was not read in source.

| question | proxima | pingora-core 0.8.1 |
|---|---|---|
| what is the h2 server session | `serve_h2_connection`, one `Pipe::call` per stream (`proxima-http/src/http2/server.rs:120-124`) | `http::v2::server::handshake` (`pingora-core-0.8.1/src/protocols/http/v2/server.rs:65`) and `HttpSession` (`:104`) |
| what is the h2 client | `H2ClientUpstream` (`proxima-http/src/http2/client.rs:119`) | `Http2Session` (`pingora-core-0.8.1/src/protocols/http/v2/client.rs:40`) |
| what implements h2 | in-tree `http2_codec` and `hpack`, enabled by `http2-native` (`proxima-http/Cargo.toml:168`) | not read here; whether it wraps the `h2` crate: upstream docs, not verified here |
| is there a reverse proxy | a pipe that hands the request to `proxima::Client` (`examples/proxy/main.rs:1-5,100`); example only | separate crate `pingora-proxy` (`pingora-core-0.8.1/src/lib.rs:33-35`); not in the registry here, not verified |
| is there load balancing | `RoundRobin`, `WeightedRoundRobin`, `LeastConn`, `WeightedLeastConn` (`proxima-patterns/src/balancer/selection.rs:230,279,395,345`); "failover" is named in the module doc (`proxima-patterns/src/balancer/mod.rs:1`) but no failover type exists in `selection.rs`; health-gated pick in `examples/load-balance/main.rs:7,64-74` | not in pingora-core; separate crate: upstream docs, not verified here |
| is there an upstream connection pool | `shared_http` wraps the hyper-util `Client`, which pools per `(scheme, host, port)` (`proxima-http/src/http1/shared_http.rs:63-67`); prime-native h1 client otherwise (`./Cargo.toml:640-651`) | `connectors/` and `upstreams/peer.rs` (`pingora-core-0.8.1/src/connectors/mod.rs`, `pingora-core-0.8.1/src/upstreams/peer.rs`); `pingora-pool` 0.8.1 in the registry |
| which TLS backends | rustls via `proxima-tls`, crypto backend aws-lc-rs (`./Cargo.toml:624,628-637`) | features `openssl`, `boringssl`, `rustls`, `s2n` (`pingora-core-0.8.1/Cargo.toml:43-67`) |
| is there h3 | native, feature `http3-native` (`proxima-http/Cargo.toml:178`) | lib docs list "Http 1.x and Http 2" only (`pingora-core-0.8.1/src/lib.rs:28`) |
| which runtime | prime default, tokio opt-in (`./Cargo.toml:531-543`) | tokio via `pingora-runtime` 0.8.1 (registry); not read further |

### What pingora provides that proxima does not

| capability | pingora cite | proxima status |
|---|---|---|
| zero-downtime upgrade, listening fds inherited from the old process | `pingora-core-0.8.1/src/lib.rs:30`, `pingora-core-0.8.1/src/server/mod.rs:82`, `:145`, `pingora-core-0.8.1/src/server/transfer_fd/mod.rs` | no equivalent found: grep `zero.downtime\|SCM_RIGHTS\|graceful.upgrade\|hot.restart` over `*.rs` (excluding `.wt/` and `target/`) hits only `proxima-process/src/fork_server.rs:25` (child I/O fds, unrelated) |
| response compression modules: gzip, brotli, zstd | `pingora-core-0.8.1/src/protocols/http/compression/{gzip,brotli,zstd}.rs` | not found in an HTTP path: grep `gzip\|brotli\|zstd` over `proxima-http/src` and `src` hits only zstd tunables for recording sinks (`src/settings/mod.rs:120-124`, `src/settings/tuning.rs:123-221`) and a recording sink option (`src/upstreams/record.rs:1002-1013`) |
| `pingora-proxy` request phases, `pingora-cache`, `pingora-load-balancing` | named only as separate crates | not verified here; not in the registry |
| production session digests (`UniqueID`, `GetTimingDigest`, `GetProxyDigest`, `GetSocketDigest`, `Peek`, `Ssl`, `Shutdown`) | listed in `docs/bench_baselines.md:63-67` | the same file says proxima does not surface most of them yet (`:67-68`) |
| boringssl, openssl, s2n TLS | `pingora-core-0.8.1/Cargo.toml:43-67` | rustls only found (`./Cargo.toml:628-637`); not exhaustive |

### What proxima provides that pingora-core does not

| capability | proxima cite | pingora status |
|---|---|---|
| native h3 server | `proxima-http/Cargo.toml:178`, `proxima-http/src/http3/native/listen.rs` | `pingora-core-0.8.1/src/lib.rs:28` lists h1 and h2 |
| tokio-free h1 and h2 drivers over futures-io | `proxima-http/src/http2/server.rs:8-16`, `proxima-http/Cargo.toml:103-113` | tokio-based: upstream docs, not verified here |
| selection strategies as pipes over upstream refs | `proxima-patterns/src/balancer/mod.rs:1-4` | in `pingora-load-balancing`, not in the registry here |
| one-core pinned runtime with connection round-robin across cores | `benches/http/h2_tail_multi_conn.rs:17-19` | pingora arm runs on default tokio (`benches/http/h2_tail_multi_conn.rs:19-21`) |

## Measured

Every cell is filled by the rerun: no cell on this page comes from an earlier run. Each row is one bench arm pair that exists in the tree today, with the `file:line` of both arms. Ratio is proxima over pingora, computed from the two value cells of the same row after the rerun. "better" is the direction that wins for that row: for RPS rows higher wins, so a ratio below 1 is a loss; for latency rows lower wins, so a ratio above 1 is a loss. The date, machine, commit and runs cells come from the provenance block that the wrapper script writes (see Run it) or, for rows the wrapper does not run, from the run that fills the row.

Facts about the arms that hold regardless of numbers:

- The pingora arm in every h2 bench is `pingora_core::protocols::http::v2::server::HttpSession` serving a fixed 200, spawned per stream with a `Digest` passed in (`benches/http/h2_vs_pingora.rs:164-220`, `benches/http/h2_vs_pingora.rs:183,190-197`). It is not `pingora-proxy`; no row here is a proxy comparison.
- `h2_vs_pingora` uses h2 prior-knowledge, no TLS or ALPN (`benches/http/h2_vs_pingora.rs:15`); the bench is still gated on the `tls` feature (`:10`).
- `h2_tail_multi_conn` runs each arm at 1, 4, 16 and 64 connections and records p50, p99 and p999 as separate criterion entries (`benches/http/h2_tail_multi_conn.rs:358,386,397,452`). `h2_tail_scaling` and the two `*_tail_vs_incumbents` benches run at concurrency 1, 10 and 100 (`benches/http/h2_tail_scaling.rs:23`, `benches/http/h2_tail_vs_incumbents.rs:282`, `benches/http/h1_tail_vs_incumbents.rs:297`); the `*_tail_vs_incumbents` benches and `h2_streaming_responses` use their own loop with an HDR histogram, not criterion.
- `proxima_native_per_core` and `proxima_on_flume` arms run proxima on a per-core runtime that round-robins accepted connections across cores; every pingora arm runs on default tokio multi-thread, work-stealing (`benches/http/h2_tail_multi_conn.rs:17-21`, `benches/h2_runtime_swap.rs:25-32`). The two sides differ in runtime as well as protocol stack, and the workload column says which proxima runtime a row uses.
- The `bench_compat_libraries` arms are named `<library>_<runtime>`; the `proxima_*` against `pingora_*` pairs of the same runtime are below, and run under the features of `scripts/bench-tokio-compat.sh`, not those of `scripts/bench-vs-pingora.sh`.
- `h2_load_5way` is the only group with proxima on the prime runtime against pingora (`benches/h2_runtime_swap.rs:25-32,454-505`); its arms are pingora, tokio_hyper, proxima_on_tokio, proxima_on_flume and proxima_on_prime.

| workload | proxima arm | incumbent arm | proxima | incumbent | ratio (proxima/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| h1_vs_pingora_loopback, loopback TCP | `proxima::Connection (loopback)` (`benches/http/h1_vs_pingora.rs:229`) | `pingora::HttpSession (loopback)` (`benches/http/h1_vs_pingora.rs:243`) | 50.78 µs (49.89 µs to 52.08 µs) | 61.28 µs (57.31 µs to 65.74 µs) | 0.83 | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median with min to max, 100 criterion samples each |
| h2_vs_pingora_warm, one stream, native server | `proxima::serve_h2_connection (native, warm)` (`benches/http/h2_vs_pingora.rs:277`) | `pingora::http::v2::HttpSession (warm)` (`benches/http/h2_vs_pingora.rs:295`) | 39.7 µs (31.3 µs to 51.89 µs) | 40.29 µs (31.26 µs to 44.12 µs) | 0.99 | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median with min to max, 100 criterion samples each |
| h2_vs_pingora_warm, one stream, external harness | `proxima::serve_h2_connection (external harness, warm)` (`benches/http/h2_vs_pingora.rs:265`) | `pingora::http::v2::HttpSession (warm)` (`benches/http/h2_vs_pingora.rs:295`) | 35.33 µs (28.42 µs to 55.32 µs) | 40.29 µs (31.26 µs to 44.12 µs) | 0.88 | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median with min to max, 100 criterion samples each |
| h2_streaming_responses (RPS and latency percentiles) | `proxima_native (default tokio)` (`benches/http/h2_streaming_responses.rs:344`) | `pingora (default tokio)` (`benches/http/h2_streaming_responses.rs:346`) | rps 6791, p50 79.74 µs, p99 745.5 µs | rps 7652, p50 127.8 µs, p99 185.5 µs | rps 0.89, p50 0.62, p99 4.02 | higher for RPS, lower for p50/p99/p999 | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median of each metric, one harness run per trial |
| h1_tail_vs_incumbents concurrency=1 | `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) | `pingora` (`benches/http/h1_tail_vs_incumbents.rs:300`) | p50 7.05 us, p99 9.80 us | p50 12.94 us, p99 21.15 us | p50 0.54, p99 0.46 | higher for RPS, lower for percentiles | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 398437 / 222451, 3 s window |
| h1_tail_vs_incumbents concurrency=10 | `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) | `pingora` (`benches/http/h1_tail_vs_incumbents.rs:300`) | p50 35.33 us, p99 56.29 us | p50 64.45 us, p99 104.51 us | p50 0.55, p99 0.54 | higher for RPS, lower for percentiles | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 841589 / 463059, 3 s window |
| h1_tail_vs_incumbents concurrency=100 | `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) | `pingora` (`benches/http/h1_tail_vs_incumbents.rs:300`) | p50 351.49 us, p99 552.96 us | p50 627.20 us, p99 916.48 us | p50 0.56, p99 0.60 | higher for RPS, lower for percentiles | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 838099 / 476113, 3 s window |
| h2_tail_vs_incumbents concurrency=1 | `proxima_native` (`benches/http/h2_tail_vs_incumbents.rs:287`) | `pingora` (`benches/http/h2_tail_vs_incumbents.rs:285`) | p50 12.00 us, p99 16.34 us | p50 15.40 us, p99 19.21 us | p50 0.78, p99 0.85 | higher for RPS, lower for percentiles | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 244190 / 191392, 3 s window |
| h2_tail_vs_incumbents concurrency=10 | `proxima_native` (`benches/http/h2_tail_vs_incumbents.rs:287`) | `pingora` (`benches/http/h2_tail_vs_incumbents.rs:285`) | p50 56.29 us, p99 101.69 us | p50 61.47 us, p99 102.91 us | p50 0.92, p99 0.99 | higher for RPS, lower for percentiles | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 522152 / 489452, 3 s window |
| h2_tail_vs_incumbents concurrency=100 | `proxima_native` (`benches/http/h2_tail_vs_incumbents.rs:287`) | `pingora` (`benches/http/h2_tail_vs_incumbents.rs:285`) | p50 459.01 us, p99 742.40 us | p50 431.36 us, p99 790.01 us | p50 1.06, p99 0.94 | higher for RPS, lower for percentiles | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 657096 / 672964, 3 s window |
| h2_tail_scaling streams=1, default tokio | `proxima_native_default_tokio` (`benches/http/h2_tail_scaling.rs:338`) | `pingora_default_tokio` (`benches/http/h2_tail_scaling.rs:365`) | 32.55 µs | 36.76 µs | 0.89 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2_tail_scaling streams=1, per-core runtime | `proxima_native_per_core` (`benches/http/h2_tail_scaling.rs:347`) | `pingora_default_tokio` (`benches/http/h2_tail_scaling.rs:365`) | 31.44 µs | 36.76 µs | 0.86 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2_tail_scaling streams=10, default tokio | `proxima_native_default_tokio` (`benches/http/h2_tail_scaling.rs:338`) | `pingora_default_tokio` (`benches/http/h2_tail_scaling.rs:365`) | 82.09 µs | 106.5 µs | 0.77 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2_tail_scaling streams=10, per-core runtime | `proxima_native_per_core` (`benches/http/h2_tail_scaling.rs:347`) | `pingora_default_tokio` (`benches/http/h2_tail_scaling.rs:365`) | 81.64 µs | 106.5 µs | 0.77 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2_tail_scaling streams=100, default tokio | `proxima_native_default_tokio` (`benches/http/h2_tail_scaling.rs:338`) | `pingora_default_tokio` (`benches/http/h2_tail_scaling.rs:365`) | 533.2 µs | 637.8 µs | 0.84 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2_tail_scaling streams=100, per-core runtime | `proxima_native_per_core` (`benches/http/h2_tail_scaling.rs:347`) | `pingora_default_tokio` (`benches/http/h2_tail_scaling.rs:365`) | 535.1 µs | 637.8 µs | 0.84 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2_tail_multi_conn connections=1, default tokio (p50, p99, p999) | `proxima_native_default_tokio` (`benches/http/h2_tail_multi_conn.rs:459`) | `pingora_default_tokio` (`benches/http/h2_tail_multi_conn.rs:487`) | p50 417 µs; p99 574.5 µs; p999 624.1 µs | p50 494.8 µs; p99 704 µs; p999 733.7 µs | p50 0.84; p99 0.82; p999 0.85 | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median of the steady phase from each trial's phased tail table (harness percentiles, not criterion) |
| h2_tail_multi_conn connections=1, per-core runtime (p50, p99, p999) | `proxima_native_per_core` (`benches/http/h2_tail_multi_conn.rs:469`) | `pingora_default_tokio` (`benches/http/h2_tail_multi_conn.rs:487`) | p50 442.9 µs; p99 647.7 µs; p999 725.5 µs | p50 494.8 µs; p99 704 µs; p999 733.7 µs | p50 0.89; p99 0.92; p999 0.99 | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median of the steady phase from each trial's phased tail table (harness percentiles, not criterion) |
| h2_tail_multi_conn connections=4, default tokio (p50, p99, p999) | `proxima_native_default_tokio` (`benches/http/h2_tail_multi_conn.rs:459`) | `pingora_default_tokio` (`benches/http/h2_tail_multi_conn.rs:487`) | not a latency (iter_custom percentile / iters) | not a latency (iter_custom percentile / iters) | n/a | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | cite benches/http/h2_tail_multi_conn.rs:386-395; the log prints the harness percentiles only at conn=1 and conn=64 |
| h2_tail_multi_conn connections=4, per-core runtime (p50, p99, p999) | `proxima_native_per_core` (`benches/http/h2_tail_multi_conn.rs:469`) | `pingora_default_tokio` (`benches/http/h2_tail_multi_conn.rs:487`) | not a latency (iter_custom percentile / iters) | not a latency (iter_custom percentile / iters) | n/a | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | cite benches/http/h2_tail_multi_conn.rs:386-395; the log prints the harness percentiles only at conn=1 and conn=64 |
| h2_tail_multi_conn connections=16, default tokio (p50, p99, p999) | `proxima_native_default_tokio` (`benches/http/h2_tail_multi_conn.rs:459`) | `pingora_default_tokio` (`benches/http/h2_tail_multi_conn.rs:487`) | not a latency (iter_custom percentile / iters) | not a latency (iter_custom percentile / iters) | n/a | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | cite benches/http/h2_tail_multi_conn.rs:386-395; the log prints the harness percentiles only at conn=1 and conn=64 |
| h2_tail_multi_conn connections=16, per-core runtime (p50, p99, p999) | `proxima_native_per_core` (`benches/http/h2_tail_multi_conn.rs:469`) | `pingora_default_tokio` (`benches/http/h2_tail_multi_conn.rs:487`) | not a latency (iter_custom percentile / iters) | not a latency (iter_custom percentile / iters) | n/a | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | cite benches/http/h2_tail_multi_conn.rs:386-395; the log prints the harness percentiles only at conn=1 and conn=64 |
| h2_tail_multi_conn connections=64, default tokio (p50, p99, p999) | `proxima_native_default_tokio` (`benches/http/h2_tail_multi_conn.rs:459`) | `pingora_default_tokio` (`benches/http/h2_tail_multi_conn.rs:487`) | p50 788 µs; p99 1.177 ms; p999 1.29 ms | p50 937.5 µs; p99 1.495 ms; p999 1.634 ms | p50 0.84; p99 0.79; p999 0.79 | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median of the steady phase from each trial's phased tail table (harness percentiles, not criterion) |
| h2_tail_multi_conn connections=64, per-core runtime (p50, p99, p999) | `proxima_native_per_core` (`benches/http/h2_tail_multi_conn.rs:469`) | `pingora_default_tokio` (`benches/http/h2_tail_multi_conn.rs:487`) | p50 614.4 µs; p99 1.245 ms; p999 1.435 ms | p50 937.5 µs; p99 1.495 ms; p999 1.634 ms | p50 0.66; p99 0.83; p999 0.88 | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median of the steady phase from each trial's phased tail table (harness percentiles, not criterion) |
| h2_per_core_vs_hyper_pingora, per request | `proxima_native_per_core` (`benches/h2_runtime_swap.rs:410`) | `pingora_default_tokio` (`benches/h2_runtime_swap.rs:428`) | 27.02 µs | 35.09 µs | 0.77 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2_load_5way, per request, proxima on prime | `proxima_on_prime` (`benches/h2_runtime_swap.rs:498`) | `pingora` (`benches/h2_runtime_swap.rs:454`) | 33.23 µs | 42.74 µs | 0.78 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2_load_5way, per request, proxima on tokio | `proxima_on_tokio` (`benches/h2_runtime_swap.rs:474`) | `pingora` (`benches/h2_runtime_swap.rs:454`) | 29.8 µs | 42.74 µs | 0.70 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2_load_5way, per request, proxima on flume | `proxima_on_flume` (`benches/h2_runtime_swap.rs:485`) | `pingora` (`benches/h2_runtime_swap.rs:454`) | 30.46 µs | 42.74 µs | 0.71 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| compat_libs_single_stream, default tokio | `proxima_default_tokio` (`benches/bench_compat_libraries.rs:633`) | `pingora_default_tokio` (`benches/bench_compat_libraries.rs:621`) | 27.43 µs | 44.19 µs | 0.62 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_single_stream, current thread | `proxima_current_thread` (`benches/bench_compat_libraries.rs:640`) | `pingora_current_thread` (`benches/bench_compat_libraries.rs:625`) | 29.87 µs | 32.95 µs | 0.91 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_single_stream, prime compat | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:647`) | `pingora_prime_compat` (`benches/bench_compat_libraries.rs:629`) | 26.12 µs | 27.48 µs | 0.95 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_h2_fanin, default tokio | `proxima_default_tokio` (`benches/bench_compat_libraries.rs:721`) | `pingora_default_tokio` (`benches/bench_compat_libraries.rs:709`) | 160.5 µs | 229.2 µs | 0.70 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_h2_fanin, current thread | `proxima_current_thread` (`benches/bench_compat_libraries.rs:728`) | `pingora_current_thread` (`benches/bench_compat_libraries.rs:713`) | 162.6 µs | 153.8 µs | 1.06 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_h2_fanin, prime compat | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:735`) | `pingora_prime_compat` (`benches/bench_compat_libraries.rs:717`) | 160.9 µs | 157 µs | 1.02 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_multicore_fanin, multi-thread | `proxima_multi_thread` (`benches/bench_compat_libraries.rs:1208`) | `pingora_multi_thread` (`benches/bench_compat_libraries.rs:1196`) | 101.7 µs | 155.5 µs | 0.65 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_multicore_fanin, per core | `proxima_per_core` (`benches/bench_compat_libraries.rs:1215`) | `pingora_per_core` (`benches/bench_compat_libraries.rs:1200`) | 104.3 µs | 122.2 µs | 0.85 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_multicore_fanin, prime compat | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:1222`) | `pingora_prime_compat` (`benches/bench_compat_libraries.rs:1204`) | 105.9 µs | 111.3 µs | 0.95 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_multicore_fanin_reuseport, per core | `proxima_reuseport_per_core` (`benches/bench_compat_libraries.rs:1604`) | `pingora_reuseport_per_core` (`benches/bench_compat_libraries.rs:1596`) | 109.7 µs | 130.5 µs | 0.84 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_multicore_fanin_reuseport, prime compat | `proxima_reuseport_prime_compat` (`benches/bench_compat_libraries.rs:1608`) | `pingora_reuseport_prime_compat` (`benches/bench_compat_libraries.rs:1600`) | 96.3 µs | 112.5 µs | 0.86 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |

## Run it

Wrapper: runs `h2_vs_pingora`, `h2_tail_multi_conn` and `h1_vs_pingora` (`scripts/bench-vs-pingora.sh:110-112`), writes `benches/RESULTS_bench-vs-pingora_<platform>.md` (`scripts/bench-vs-pingora.sh:36`) and stamps a provenance block (UTC date, machine, load average, commit, rustc) into it (`:120`, `scripts/_bench-common.sh:198-235`). That block fills the date, machine and commit cells. `TRIALS=5` gives 5-trial medians (`scripts/bench-vs-pingora.sh:9-15`, `:27`) and fills the runs cell. Criterion output is read from `${CARGO_TARGET_DIR:-target}/criterion` (`:37`).

```sh
TRIALS=5 scripts/bench-vs-pingora.sh
```

The script `scripts/bench-vs-pingora.sh` passes `http1,http2,tcp,runtime-tokio,runtime-prime-full,tls,http-hyper` (`:35`); `http-hyper` is needed because these benches also carry a hyper arm (`:29-34`). Its comment at `:29-34` records that an earlier `|| true` swallowed a missing-feature error. A failed bench is now recorded by `run_bench_logged` (`scripts/_bench-common.sh:172-187`) and the script exits 1 at the end through `report_bench_failures` (`scripts/bench-vs-pingora.sh:266`; `scripts/_bench-common.sh:189-196`), but the results file is written before that exit, so when a results cell stays `pending`, read the per-bench log under its `LOGS_DIR` (`scripts/bench-vs-pingora.sh:38`).

Rows the wrapper does not run, from the repo root:

| rows | command | required-features |
|---|---|---|
| `h2_tail_vs_incumbents` (concurrency 1/10/100, own loop with HDR histogram, `benches/http/h2_tail_vs_incumbents.rs:13-15`) | `cargo bench --bench h2_tail_vs_incumbents --features http2,tls,http-hyper` | `./Cargo.toml:1355` |
| `h1_tail_vs_incumbents` | `cargo bench --bench h1_tail_vs_incumbents --features http-hyper` | `./Cargo.toml:1497` |
| `h2_tail_scaling` | `cargo bench --bench h2_tail_scaling --features http2,runtime-tokio,http-hyper` | `./Cargo.toml:1397` |
| `h2_streaming_responses` | `cargo bench --bench h2_streaming_responses --features http2,runtime-tokio,http-hyper` | `./Cargo.toml:1409` |
| `h2_per_core_vs_hyper_pingora`, `h2_load_5way` | `cargo bench --bench h2_runtime_swap --features http2,runtime-tokio,runtime-prime-executor,runtime-prime-inbox-alloc,runtime-prime-reactor,runtime-prime-bgpool,http-hyper` | `./Cargo.toml:1391` |
| `compat_libs_*` | `scripts/bench-tokio-compat.sh` (no `TRIALS` support; its provenance block fills date, machine and commit; its results file parses `compat_libs_single_stream`, `compat_libs_h2_fanin` and `compat_libs_multicore_fanin` only, `scripts/bench-tokio-compat.sh:76-131`, so the `_reuseport` rows come from the criterion output) or `cargo bench --bench bench_compat_libraries --features runtime-tokio,runtime-prime-executor,runtime-prime-inbox-alloc,runtime-prime-reactor,runtime-prime-bgpool,prime-tokio-compat,http2,tcp,http1` | `./Cargo.toml:1268` |

The wrapper's three benches by the same `cargo bench` form, for a single arm: `h2_vs_pingora` (`cargo bench --bench h2_vs_pingora --features http2,tls,http-hyper`, `./Cargo.toml:1348`), `h1_vs_pingora` (`cargo bench --bench h1_vs_pingora --features http-hyper`, `./Cargo.toml:1491`), `h2_tail_multi_conn` (`cargo bench --bench h2_tail_multi_conn --features http2,runtime-tokio,http-hyper`, `./Cargo.toml:1403`).

## Gaps

Benches or arms that do not exist yet, and what would close each.

| missing | closes it |
|---|---|
| no proxy comparison: the pingora arm serves a fixed 200 (`benches/http/h2_vs_pingora.rs:164-220`) | a bench arm using `pingora-proxy` against `examples/proxy/main.rs`'s forwarding pipe; needs `pingora-proxy` added as a dev-dependency (absent from `./Cargo.toml:455-456`) |
| no TLS arm in `h2_vs_pingora` (prior-knowledge only, `benches/http/h2_vs_pingora.rs:15`) | an h2 arm over TLS for both sides |
| zero-downtime upgrade, compression, load balancing and cache have no head-to-head | a feature-parity table filled from `pingora-proxy`, `pingora-cache` and `pingora-load-balancing` sources, none of which are in the registry here |
| `h2_tail_vs_incumbents` and `h1_tail_vs_incumbents` write HDR reports to stdout, not to a results table (`scripts/bench-vs-pingora.sh` does not run them); `h2_streaming_responses` has a pingora arm too, but `scripts/bench-vs-hyper.sh` runs it and parses its HDR report (`scripts/bench-vs-hyper.sh:186-213`), not this wrapper | add the two tail benches to the wrapper and parse their reports; for `h2_streaming_responses`, read the hyper wrapper's results file |
| `bench_compat_libraries` is run by `scripts/bench-tokio-compat.sh`, not by `scripts/bench-vs-pingora.sh`, and neither reads `TRIALS` for it | add its pingora pairs to the pingora wrapper's parse |
| stale comment | `benches/h2_runtime_swap.rs:32-34` says the `proxima_on_prime` arm is "NOT YET", yet the arm exists (`:498`); fix the header comment |

## Where the designs differ

| axis | proxima | pingora-core |
|---|---|---|
| scope of the counterpart | server drivers plus pipes; a proxy is a pipe holding a `Client` (`examples/proxy/main.rs:1-5`) | core protocol and service layer; the proxy framework lives in `pingora-proxy` (`pingora-core-0.8.1/src/lib.rs:33-35`) |
| h2 loop | one task per connection, hand-rolled biased poll (`proxima-http/src/http2/server.rs:18-29,108-110`) | per-stream `HttpSession` built from `from_h2_conn`, each handled in its own `tokio::spawn` in the bench (`benches/http/h2_vs_pingora.rs:183,193,197`) |
| per-session state | minimal; session digests not surfaced (`docs/bench_baselines.md:63-68`) | `Digest` passed to every session (`benches/http/h2_vs_pingora.rs:190-193`) |
| upgrade model | no fd handoff found (grep above) | listening fds acquired from the old process on upgrade (`pingora-core-0.8.1/src/server/mod.rs:82`) |
| core placement | per-core runtime round-robins accepted connections across cores (`benches/http/h2_tail_multi_conn.rs:17-19`) | default tokio work-stealing in the benches (`benches/http/h2_tail_multi_conn.rs:19-21`) |
