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

Status: the Measured table below is structured and empty. Every value cell reads `rerun pending` until the rerun fills it.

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
| h1_vs_pingora_loopback, loopback TCP | `proxima::Connection (loopback)` (`benches/http/h1_vs_pingora.rs:229`) | `pingora::HttpSession (loopback)` (`benches/http/h1_vs_pingora.rs:243`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_vs_pingora_warm, one stream, native server | `proxima::serve_h2_connection (native, warm)` (`benches/http/h2_vs_pingora.rs:277`) | `pingora::http::v2::HttpSession (warm)` (`benches/http/h2_vs_pingora.rs:295`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_vs_pingora_warm, one stream, external harness | `proxima::serve_h2_connection (external harness, warm)` (`benches/http/h2_vs_pingora.rs:265`) | `pingora::http::v2::HttpSession (warm)` (`benches/http/h2_vs_pingora.rs:295`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_streaming_responses (RPS and latency percentiles) | `proxima_native (default tokio)` (`benches/http/h2_streaming_responses.rs:344`) | `pingora (default tokio)` (`benches/http/h2_streaming_responses.rs:346`) | rerun pending | rerun pending | rerun pending | higher for RPS, lower for p50/p99/p999 | rerun pending | rerun pending | rerun pending | rerun pending |
| h1_tail_vs_incumbents concurrency=1 | `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) | `pingora` (`benches/http/h1_tail_vs_incumbents.rs:300`) | rerun pending | rerun pending | rerun pending | higher for RPS, lower for percentiles | rerun pending | rerun pending | rerun pending | rerun pending |
| h1_tail_vs_incumbents concurrency=10 | `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) | `pingora` (`benches/http/h1_tail_vs_incumbents.rs:300`) | rerun pending | rerun pending | rerun pending | higher for RPS, lower for percentiles | rerun pending | rerun pending | rerun pending | rerun pending |
| h1_tail_vs_incumbents concurrency=100 | `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) | `pingora` (`benches/http/h1_tail_vs_incumbents.rs:300`) | rerun pending | rerun pending | rerun pending | higher for RPS, lower for percentiles | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_vs_incumbents concurrency=1 | `proxima_native` (`benches/http/h2_tail_vs_incumbents.rs:287`) | `pingora` (`benches/http/h2_tail_vs_incumbents.rs:285`) | rerun pending | rerun pending | rerun pending | higher for RPS, lower for percentiles | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_vs_incumbents concurrency=10 | `proxima_native` (`benches/http/h2_tail_vs_incumbents.rs:287`) | `pingora` (`benches/http/h2_tail_vs_incumbents.rs:285`) | rerun pending | rerun pending | rerun pending | higher for RPS, lower for percentiles | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_vs_incumbents concurrency=100 | `proxima_native` (`benches/http/h2_tail_vs_incumbents.rs:287`) | `pingora` (`benches/http/h2_tail_vs_incumbents.rs:285`) | rerun pending | rerun pending | rerun pending | higher for RPS, lower for percentiles | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_scaling streams=1, default tokio | `proxima_native_default_tokio` (`benches/http/h2_tail_scaling.rs:338`) | `pingora_default_tokio` (`benches/http/h2_tail_scaling.rs:365`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_scaling streams=1, per-core runtime | `proxima_native_per_core` (`benches/http/h2_tail_scaling.rs:347`) | `pingora_default_tokio` (`benches/http/h2_tail_scaling.rs:365`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_scaling streams=10, default tokio | `proxima_native_default_tokio` (`benches/http/h2_tail_scaling.rs:338`) | `pingora_default_tokio` (`benches/http/h2_tail_scaling.rs:365`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_scaling streams=10, per-core runtime | `proxima_native_per_core` (`benches/http/h2_tail_scaling.rs:347`) | `pingora_default_tokio` (`benches/http/h2_tail_scaling.rs:365`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_scaling streams=100, default tokio | `proxima_native_default_tokio` (`benches/http/h2_tail_scaling.rs:338`) | `pingora_default_tokio` (`benches/http/h2_tail_scaling.rs:365`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_scaling streams=100, per-core runtime | `proxima_native_per_core` (`benches/http/h2_tail_scaling.rs:347`) | `pingora_default_tokio` (`benches/http/h2_tail_scaling.rs:365`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_multi_conn connections=1, default tokio (p50, p99, p999) | `proxima_native_default_tokio` (`benches/http/h2_tail_multi_conn.rs:459`) | `pingora_default_tokio` (`benches/http/h2_tail_multi_conn.rs:487`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_multi_conn connections=1, per-core runtime (p50, p99, p999) | `proxima_native_per_core` (`benches/http/h2_tail_multi_conn.rs:469`) | `pingora_default_tokio` (`benches/http/h2_tail_multi_conn.rs:487`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_multi_conn connections=4, default tokio (p50, p99, p999) | `proxima_native_default_tokio` (`benches/http/h2_tail_multi_conn.rs:459`) | `pingora_default_tokio` (`benches/http/h2_tail_multi_conn.rs:487`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_multi_conn connections=4, per-core runtime (p50, p99, p999) | `proxima_native_per_core` (`benches/http/h2_tail_multi_conn.rs:469`) | `pingora_default_tokio` (`benches/http/h2_tail_multi_conn.rs:487`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_multi_conn connections=16, default tokio (p50, p99, p999) | `proxima_native_default_tokio` (`benches/http/h2_tail_multi_conn.rs:459`) | `pingora_default_tokio` (`benches/http/h2_tail_multi_conn.rs:487`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_multi_conn connections=16, per-core runtime (p50, p99, p999) | `proxima_native_per_core` (`benches/http/h2_tail_multi_conn.rs:469`) | `pingora_default_tokio` (`benches/http/h2_tail_multi_conn.rs:487`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_multi_conn connections=64, default tokio (p50, p99, p999) | `proxima_native_default_tokio` (`benches/http/h2_tail_multi_conn.rs:459`) | `pingora_default_tokio` (`benches/http/h2_tail_multi_conn.rs:487`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_multi_conn connections=64, per-core runtime (p50, p99, p999) | `proxima_native_per_core` (`benches/http/h2_tail_multi_conn.rs:469`) | `pingora_default_tokio` (`benches/http/h2_tail_multi_conn.rs:487`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_per_core_vs_hyper_pingora, per request | `proxima_native_per_core` (`benches/h2_runtime_swap.rs:410`) | `pingora_default_tokio` (`benches/h2_runtime_swap.rs:428`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_load_5way, per request, proxima on prime | `proxima_on_prime` (`benches/h2_runtime_swap.rs:498`) | `pingora` (`benches/h2_runtime_swap.rs:454`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_load_5way, per request, proxima on tokio | `proxima_on_tokio` (`benches/h2_runtime_swap.rs:474`) | `pingora` (`benches/h2_runtime_swap.rs:454`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_load_5way, per request, proxima on flume | `proxima_on_flume` (`benches/h2_runtime_swap.rs:485`) | `pingora` (`benches/h2_runtime_swap.rs:454`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_single_stream, default tokio | `proxima_default_tokio` (`benches/bench_compat_libraries.rs:633`) | `pingora_default_tokio` (`benches/bench_compat_libraries.rs:621`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_single_stream, current thread | `proxima_current_thread` (`benches/bench_compat_libraries.rs:640`) | `pingora_current_thread` (`benches/bench_compat_libraries.rs:625`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_single_stream, prime compat | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:647`) | `pingora_prime_compat` (`benches/bench_compat_libraries.rs:629`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_h2_fanin, default tokio | `proxima_default_tokio` (`benches/bench_compat_libraries.rs:721`) | `pingora_default_tokio` (`benches/bench_compat_libraries.rs:709`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_h2_fanin, current thread | `proxima_current_thread` (`benches/bench_compat_libraries.rs:728`) | `pingora_current_thread` (`benches/bench_compat_libraries.rs:713`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_h2_fanin, prime compat | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:735`) | `pingora_prime_compat` (`benches/bench_compat_libraries.rs:717`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_multicore_fanin, multi-thread | `proxima_multi_thread` (`benches/bench_compat_libraries.rs:1208`) | `pingora_multi_thread` (`benches/bench_compat_libraries.rs:1196`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_multicore_fanin, per core | `proxima_per_core` (`benches/bench_compat_libraries.rs:1215`) | `pingora_per_core` (`benches/bench_compat_libraries.rs:1200`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_multicore_fanin, prime compat | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:1222`) | `pingora_prime_compat` (`benches/bench_compat_libraries.rs:1204`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_multicore_fanin_reuseport, per core | `proxima_reuseport_per_core` (`benches/bench_compat_libraries.rs:1604`) | `pingora_reuseport_per_core` (`benches/bench_compat_libraries.rs:1596`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_multicore_fanin_reuseport, prime compat | `proxima_reuseport_prime_compat` (`benches/bench_compat_libraries.rs:1608`) | `pingora_reuseport_prime_compat` (`benches/bench_compat_libraries.rs:1600`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |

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
