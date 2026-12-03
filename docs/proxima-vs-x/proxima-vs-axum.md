# proxima vs axum

Counterpart: proxima's server surface. `ListenProtocol::serve` per protocol
(`proxima-listen/src/registry.rs:190-206`), a `ListenRegistry`
(`proxima-listen/src/registry.rs:412`), `PrimeServeExt::serve_http` (`src/runtime.rs:344-349`), and
`Router`/`RoutingPipe` in `proxima-primitives/src/pipe/routing.rs:194,264`.
Incumbent: axum 0.8.9, the version in `tools/rekt/Cargo.lock:246-247` and
`./Cargo.lock:436-437`, read from
`<cargo registry src>/index.crates.io-1949cf8c6b5b557f/axum-0.8.9/`. axum is a
dev-dependency of `tools/rekt` (`tools/rekt/Cargo.toml:73`, `axum = "0.8"`,
default features).

Default features give axum h1 only: `default` lists `http1`, `tokio`, not
`http2` (`axum-0.8.9/Cargo.toml:81-91`; `http2` at `:102`). So the one head-to-head
arm is h1. No axum arm exists for h2 or h3: `bench_server_h2` and
`bench_server_h3` serve proxima only (`tools/rekt/Cargo.toml:93-95,101-103`).

## Answer table

| question | proxima | axum 0.8.9 |
|---|---|---|
| serve entry | `ListenProtocol::serve(bind, dispatch, spec, context, shutdown)` (`proxima-listen/src/registry.rs:199-206`); `PrimeServeExt::serve_http(bind, pipe)` (`src/runtime.rs:344-349`) | `axum::serve(listener, make_service)`, needs `tokio` and `http1` or `http2` (`axum-0.8.9/src/serve/mod.rs:96-97`) |
| routing | `RoutingPipe::route(pattern, pipe)`, `route_with_methods`, `fallback` (`proxima-primitives/src/pipe/routing.rs:281,287,299`); `Router::route_with_params` scans mounts in order, first match wins (`proxima-primitives/src/pipe/routing.rs:240-249`); `App::mount` (`src/app.rs:729`) | `Router::route(path, MethodRouter)`, `nest`, `fallback` (`axum-0.8.9/src/routing/mod.rs:178,209,345`) |
| extractors | none found: grep for `FromRequest` over `src`, `proxima-primitives/src`, `proxima-http/src` returns 0 hits. A handler gets `Request<Bytes>` (`proxima-primitives/src/pipe/request.rs:265-282`), which holds `method`, `path`, `query`, `metadata`, `payload`; path params come from `PathPattern::matches` as `BTreeMap<String, String>` (`pipe/path_pattern.rs:53`) | typed extractors: traits `FromRequestParts` and `FromRequest` live in `axum-core-0.5.6/src/extract/mod.rs:53,79`; `Path<T>` (`axum-0.8.9/src/extract/path/mod.rs:153`, impl `:157`), `State<S>`, `Query`, `ws` (`axum-0.8.9/src/extract/`) |
| middleware | pipes wrapping a pipe: `Retry` (`proxima-primitives/src/pipe/retry.rs:135`), `RateLimit` (`pipe/rate_limit.rs:113`); both implement `SendPipe` (`proxima-primitives/src/pipe/retry.rs:330`, `rate_limit.rs:438`) and `Pipe` (`proxima-primitives/src/pipe/retry.rs:365`, `rate_limit.rs:474`), the same traits handlers implement (`pipe/primitives.rs:91,114`) | tower layers: `Router::layer`, `route_layer` (`axum-0.8.9/src/routing/mod.rs:303,321`); `middleware::from_fn` (`axum-0.8.9/src/middleware/from_fn.rs:114`) |
| state | no state extractor found; the bench handler is a struct implementing `SendPipe` and owns its fields (`tools/rekt/examples/bench_server.rs:21-34`); per-listener `ServeContext` carries telemetry, runtime, factories (`proxima-listen/src/registry.rs:46-68`) | `State<S>` (`axum-0.8.9/src/extract/state.rs:301`), set with `Router::with_state` (`axum-0.8.9/src/routing/mod.rs:408`) |
| websockets | `WebSocketListener` implementing `StreamListener` (`proxima-http/src/websocket/mod.rs:166,188`); feature `websocket` pulls tokio and `proxima-net/tokio` (`proxima-http/Cargo.toml:207`) | `WebSocketUpgrade` extractor (`axum-0.8.9/src/extract/ws.rs:135`); feature `ws`, off by default (`axum-0.8.9/Cargo.toml:133`) |
| h2 and h3 | h2: `serve_h2_connection`, one `Pipe::call` per stream (`proxima-http/src/http2/server.rs:120-124`); h3: native `H3NativeListenProtocol` (`proxima-http/src/http3/native/listen.rs:186`) | h2 behind feature `http2`, off by default (`axum-0.8.9/Cargo.toml:102`); no h3 mention in `axum-0.8.9/README.md` or `axum-0.8.9/src/lib.rs` (grep for `http3`, `h3`, `quic`: 0 hits) |
| runtime | prime by default, tokio opt-in (`./Cargo.toml:531-543`); h1 bench server uses `PrimeRuntime::new(cores)` (`tools/rekt/examples/bench_server.rs:50`) | tokio only: `serve` is gated on feature `tokio` (`axum-0.8.9/src/serve/mod.rs:96`); bench arm uses `tokio::runtime::Builder::new_multi_thread` (`tools/rekt/examples/bench_server_axum.rs:31-34`) |
| no_std | `proxima-listen` base tier is `no_std` + no alloc: the admission FSM and preface classifier only (`proxima-listen/src/lib.rs:3-10`); the registry and serve surface need `std`. `proxima-http` has no `no_std` attribute (grep of `proxima-http/src/lib.rs`: 0 hits) | no `no_std` attribute in `src/lib.rs` (grep: 0 hits); depends on hyper and tokio |

## Measured

Every number here comes from a fresh run. Every cell below is `rerun pending`
until a fresh run at a known commit fills it. Nothing recorded earlier is
repeated here.

The arm: `tools/rekt/examples/bench_server.rs:36` (proxima h1, prime runtime) against
`tools/rekt/examples/bench_server_axum.rs:13` (axum h1, tokio multi-thread, calls
`axum::serve`, `:40`). Both answer a fixed 200 with body `ok`
(`bench_server_axum.rs:1-3`, `bench_server.rs:32`), so the comparison is the
stack underneath, not routing or extractors. `tools/rekt/scripts/bench_h1_matrix.sh`
drives each server with wrk (`:168-180`) and with rekt's `rekt_load` example
(`:182-190`) at 4 generator threads x 32 connections for 10 s
(`:23,26-27`), for each server core count in `CORES_LIST`, default `1 2 4 8` (`:25`).
Each row below holds one value per core count, in that order. Ratio is proxima
over axum.

| arm | server cores | proxima | axum | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|
| rps, wrk generator (`bench_h1_matrix.sh:168-180`) | 1 2 4 8 | rerun pending | rerun pending | rerun pending | higher | rerun pending | rerun pending | rerun pending | rerun pending |
| rps, rekt generator (`:182-190`) | 1 2 4 8 | rerun pending | rerun pending | rerun pending | higher | rerun pending | rerun pending | rerun pending | rerun pending |
| p50 ms, wrk `--latency` (`:173`) | 1 2 4 8 | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| p99 ms, wrk `--latency` (`:174`) | 1 2 4 8 | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| ttfb ms, warm single-request curl median of 5 (`:125-130`) | 1 2 4 8 | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| server cpu%, sampled during the load window (`:99-123`) | 1 2 4 8 | rerun pending | rerun pending | rerun pending | not a win/loss metric | rerun pending | rerun pending | rerun pending | rerun pending |
| server peak rss MB (`:116-123`) | 1 2 4 8 | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |

How to read a fresh file: rps, p50, p99, cpu and rss are each the median
across all trials, and errors are summed (`tools/rekt/scripts/bench_h1_matrix.sh:10-11`, `:224-228`). The CoV
column is of rps only (`:224`). The file opens with the provenance block
(`:35`, `:247`), which fills the date, machine and commit cells; the CPU
model comes from that block too.

What this arm does not cover: any route table, extractor, middleware stack,
state, websocket, h2 or h3 on axum.

Other result files that exist and carry no axum arm:
`tools/rekt/benches/RESULTS_tournament_host-b-linux-x86_64.md` runs rekt, wrk,
oha and h2load against proxima's own servers (`:10-11`), and
`docs/bench-campaigns/2026-07-01-incumbent-matrix.md` compares against nginx
(`:7-8`; grep for `axum`: 0 hits).

## Run it

The wrapper builds both servers in release, then drives each with wrk and rekt
across core counts (`tools/rekt/scripts/bench_h1_matrix.sh:2-16`, `:55-58`). It
needs `wrk`, `jq`, `curl` and `lsof` on PATH (`:13`, `:36`, `:53`), refuses a
port that already has a listener (`:67-75`), and writes
`tools/rekt/benches/RESULTS_h1_matrix_<platform>.md` (the script, `tools/rekt/scripts/bench_h1_matrix.sh:40`). The proxima
build line passes `--features scheduler` (`:56-57`), the feature
`bench_server` requires (`tools/rekt/Cargo.toml:89-91`); the axum build line
passes none (`tools/rekt/scripts/bench_h1_matrix.sh:58`).

```sh
cd <repo root>/tools/rekt && scripts/bench_h1_matrix.sh 10 3
```

Args are `duration_secs trials` (`tools/rekt/scripts/bench_h1_matrix.sh:18`, `:23-24`). Env: `CORES_LIST="1 2 4 8"`,
`GEN_THREADS=4`, `CONNS_PER_THREAD=32`, `PORT_BASE=8180` (`:20`). The script's
header says local numbers are harness validation and the bench box is
authoritative (`:15-16`).

Single servers by hand, from `tools/rekt` (build lines from the script, `tools/rekt/scripts/bench_h1_matrix.sh:56-58`):

| target | command | required-features |
|---|---|---|
| `bench_server` (proxima h1) | `cargo run --release --features scheduler --example bench_server -- 127.0.0.1:8080 2` | `tools/rekt/Cargo.toml:89-91` |
| `bench_server_axum` | `cargo run --release --example bench_server_axum -- 127.0.0.1:8080 2` | none; no `[[example]]` entry, axum and tokio are dev-dependencies (`tools/rekt/Cargo.toml:64,73-74`) |
| `bench_server_h2` (proxima h2c, no axum arm) | `cargo run --release --features scheduler --example bench_server_h2 -- 127.0.0.1:8090 2` | `tools/rekt/Cargo.toml:93-95` |
| `bench_server_h3` (proxima h3, no axum arm) | `cargo run --release --features scheduler --example bench_server_h3 -- 127.0.0.1:8094 2` | `tools/rekt/Cargo.toml:101-103` |

The last arg is the core count (`bench_server_axum.rs:25-28`). Commands were not
executed for this page.

## Gaps

Arms that do not exist yet.

| missing arm | closes it |
|---|---|
| axum h2 | enable axum feature `http2` in the dev-dependency `axum`, `tools/rekt/Cargo.toml:73` and add a `bench_server_axum_h2` example beside `bench_server_h2` |
| axum h3 | none within axum (no h3 in axum 0.8.9); needs a different h3 incumbent |
| routing, extractor, middleware or state workload; both servers return a fixed `ok` | an axum and a proxima handler with a path param and a layer, same response |
| websocket | a websocket echo arm on both sides |

## Where the designs differ

| axis | proxima | axum |
|---|---|---|
| handler shape | any `Pipe` or `SendPipe` over `Request<Bytes>`/`Response<Bytes>`; routing, retry and rate limit wrap the same traits (`proxima-primitives/src/pipe/primitives.rs:91,114`, `routing.rs:264`) | a function whose arguments are extractors, via the `Handler` trait (`axum-0.8.9/src/handler/mod.rs:148`) |
| route lookup | ordered scan, first match wins (`proxima-primitives/src/pipe/routing.rs:244-248`) | upstream docs, not verified here |
| listening | `ListenProtocol` objects in a registry, one per protocol; the `serve` future is built on the destination core (`proxima-listen/src/registry.rs:190-206,412`) | one `serve(listener, make_service)` over a tokio `TcpListener` (`tools/rekt/examples/bench_server_axum.rs:38-40`) |
| request body | `Request<Bytes>` buffered, plus optional `stream` for uploads (`proxima-primitives/src/pipe/request.rs:275-280`) | upstream docs, not verified here |
| runtime coupling | prime default, tokio optional (`./Cargo.toml:531-543`) | tokio required for `serve` (`axum-0.8.9/src/serve/mod.rs:96`) |
