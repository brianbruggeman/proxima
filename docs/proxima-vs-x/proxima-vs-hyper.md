# proxima vs hyper

Counterpart: proxima-http's native h1 and h2 server and client, built on the
sans-IO codecs in proxima-protocols. Incumbent: hyper 1.11.0 (`./Cargo.lock:2318-2319`),
read from `<cargo registry src>/index.crates.io-1949cf8c6b5b557f/hyper-1.11.0/`.

Status: the Measured table below is structured and empty. Every value cell reads `rerun pending` until the rerun fills it.

## Answer table

One row per question. "upstream docs, not verified here" means the incumbent cell was not read in source.

| question | proxima | hyper 1.11.0 |
|---|---|---|
| what is the h1 server entry point | `serve_connection` (`proxima-http/src/http1/serve.rs:202`) and `serve_h1_connection` (`:143`); generic over `futures::io::AsyncRead + AsyncWrite` (`:26,212`) | `hyper::server::conn::http1` (`hyper-1.11.0/src/server/conn/mod.rs:18`; used at `benches/http/h1_vs_hyper.rs:29`); needs an io adapter, `TokioIo` (`:31`) |
| what is the h2 server entry point | `serve_h2_connection` (`proxima-http/src/http2/server.rs:124`), one task per connection (`:18-20`) | `hyper::server::conn::http2` (`hyper-1.11.0/src/server/conn/mod.rs:20`; used at `benches/http/h2_vs_hyper.rs:30,125`) |
| what parses h1 | `httparse` via the `http1_codec` feature (`proxima-protocols/Cargo.toml:225`) | `httparse` behind hyper's feature `http1` (`hyper-1.11.0/Cargo.toml:87-93`) |
| what does h2 framing and HPACK | in-tree `http2_codec` (`proxima-protocols/src/http2_codec/`) and `hpack`, enabled by `http2-native` (`proxima-http/Cargo.toml:168`) | `h2` crate behind hyper's feature `http2` (`hyper-1.11.0/Cargo.toml:94-99`); `h2` 0.4.15 at `./Cargo.lock:2056-2057` |
| does it need tokio | not for `http1-native` and `http2-native` (`proxima-http/src/http2/server.rs:8-16`). `proxima-http`'s own `http2` feature does pull tokio (`proxima-http/Cargo.toml:169`); the root crate's `http2` feature maps to `http2-native` only (`./Cargo.toml:619`) | no runtime in core; the caller supplies one through `hyper::rt` (`hyper-1.11.0/src/rt/`) |
| what h2 settings does the server announce | max_concurrent_streams 100, window 65,535, frame 16,384 (`proxima-http/src/http2/server.rs:76-82`) | upstream docs, not verified here |
| is there h3 | native, feature `http3-native` (`proxima-http/Cargo.toml:178`) | upstream docs, not verified here |
| what is the h1 client | prime-native h1 client: feature `http-prime-deps` enables `proxima-http/http1-stream-client` (`./Cargo.toml:640-651`, `proxima-http/Cargo.toml:140`); it is the default `"http"` backend (`./Cargo.toml:643-645`) | `hyper-util` legacy `Client`; proxima wraps it at `proxima-http/src/http1/shared_http.rs:4-7` |
| what is the h2 client | `H2ClientUpstream` (`proxima-http/src/http2/client.rs:119`) | upstream docs, not verified here |

### What `http-hyper` is for

`http-hyper = ["tokio", "http1", "dep:hyper", "dep:hyper-util", "tokio-runtime"]`
(`./Cargo.toml:694`). It is an opt-out, not a requirement (`./Cargo.toml:690-693`).

| use | where |
|---|---|
| restores the hyper-backed `"http"` upstream (`HttpPipeFactory`) where prime is unavailable or opted out | `./Cargo.toml:690-693`, `src/load.rs:351-362` |
| registers the hyper factory as `"http-tokio"`, chosen per upstream with `"wire":"tokio"` when both wires are built | `src/load.rs:87-99` (alias type), `:363-374` (registration), `:618-621` (selection) |
| gates these comparison benches: `bench_runtime_compat`, `network_throughput`, `h1_vs_hyper`, `h1_streaming`, `h2_vs_hyper`, `h2_vs_pingora`, `h2_tail_vs_incumbents`, `h2_native_vs_h2_crate_alloc`, `h2_runtime_swap`, `h2_tail_scaling`, `h2_tail_multi_conn`, `h2_streaming_responses`, `h1_vs_pingora`, `h1_tail_vs_incumbents` | `./Cargo.toml:1263,1297,1312,1318,1341,1348,1355,1385,1391,1397,1403,1409,1491,1494,1497`; `scripts/bench-vs-hyper.sh:27-34` |
| separately, `proxima-http`'s feature `http1` pulls hyper for the legacy client and tokio listener | `proxima-http/Cargo.toml:103-121` |

`http-hyper` alone is plaintext; the hyper client gets TLS only with `tls`
(`tests/e2e/ptu_https_wire.rs:3-4`).

## Measured

Every cell is filled by the rerun: no cell on this page comes from an earlier run. Each row is one bench arm pair that exists in the tree today, with the `file:line` of both arms. Ratio is proxima over hyper, computed from the two value cells of the same row after the rerun. "better" is the direction that wins for that row: for RPS rows higher wins, so a ratio below 1 is a loss; for latency, allocation and byte rows lower wins, so a ratio above 1 is a loss. The date, machine, commit and runs cells come from the provenance block that the wrapper script writes (see Run it) or, for rows the wrapper does not run, from the run that fills the row.

Facts about the arms that hold regardless of numbers:

- `h1_vs_hyper` and `h1_streaming` drive both servers over an in-process `tokio::io::duplex` transport, not a socket (`benches/http/h1_vs_hyper.rs:76,151`, `benches/http/h1_streaming.rs:208,274`); `h1_vs_pingora` is the loopback TCP h1 comparison (`benches/http/h1_vs_pingora.rs:222`).
- `h1_vs_hyper` has two proxima arms: `proxima::Connection (in-process)` and `proxima::Connection (duplex transport, async server task)`; both are paired with the one hyper arm.
- `h2_tail_multi_conn` runs each arm at 1, 4, 16 and 64 connections and records p50, p99 and p999 as separate criterion entries (`benches/http/h2_tail_multi_conn.rs:358,386,397,452`). `h2_tail_scaling` and the two `*_tail_vs_incumbents` benches run at concurrency 1, 10 and 100 (`benches/http/h2_tail_scaling.rs:23`, `benches/http/h2_tail_vs_incumbents.rs:282`, `benches/http/h1_tail_vs_incumbents.rs:297`); the `*_tail_vs_incumbents` benches and `h2_streaming_responses` use their own loop with an HDR histogram, not criterion.
- `proxima_native_per_core` arms run proxima on the per-core runtime, which round-robins accepted connections across cores; the hyper arm runs on default tokio multi-thread (`benches/http/h2_tail_multi_conn.rs:17-21`). The two sides therefore differ in runtime as well as protocol stack, and the per-core rows say so in their workload column.
- The `bench_compat_libraries` arms are named `<library>_<runtime>`; the `proxima_*` against `hyper_*` pairs of the same runtime are below, and run under the features of `scripts/bench-tokio-compat.sh`, not those of `scripts/bench-vs-hyper.sh`.
- `network_throughput` is not a hyper comparison: it drives a proxima listener with a hyper client and measures proxima only (`benches/network_throughput.rs:11-16`); it has no row.

| workload | proxima arm | incumbent arm | proxima | incumbent | ratio (proxima/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| h1_end_to_end, in-process duplex | `proxima::Connection (in-process)` (`benches/http/h1_vs_hyper.rs:113`) | `hyper::server::conn::http1 (duplex transport)` (`benches/http/h1_vs_hyper.rs:76`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h1_end_to_end, duplex with async server task | `proxima::Connection (duplex transport, async server task)` (`benches/http/h1_vs_hyper.rs:151`) | `hyper::server::conn::http1 (duplex transport)` (`benches/http/h1_vs_hyper.rs:76`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h1_streaming_vs_hyper, duplex | `proxima::Connection streaming (duplex)` (`benches/http/h1_streaming.rs:274`) | `hyper::server::conn::http1 streaming (duplex)` (`benches/http/h1_streaming.rs:208`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h1_vs_pingora_loopback, loopback TCP (hyper arm) | `proxima::Connection (loopback)` (`benches/http/h1_vs_pingora.rs:229`) | `hyper::server::conn::http1 (loopback)` (`benches/http/h1_vs_pingora.rs:236`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_end_to_end_warm, one stream, per request | `proxima::serve_h2_connection (warm)` (`benches/http/h2_vs_hyper.rs:178`) | `hyper::server::conn::http2 (warm)` (`benches/http/h2_vs_hyper.rs:187`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_vs_pingora_warm, one stream (hyper arm), native server | `proxima::serve_h2_connection (native, warm)` (`benches/http/h2_vs_pingora.rs:277`) | `hyper::http2::Builder (warm)` (`benches/http/h2_vs_pingora.rs:286`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_vs_pingora_warm, one stream (hyper arm), external harness | `proxima::serve_h2_connection (external harness, warm)` (`benches/http/h2_vs_pingora.rs:265`) | `hyper::http2::Builder (warm)` (`benches/http/h2_vs_pingora.rs:286`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_streaming_responses (RPS and latency percentiles) | `proxima_native (default tokio)` (`benches/http/h2_streaming_responses.rs:344`) | `hyper (default tokio)` (`benches/http/h2_streaming_responses.rs:345`) | rerun pending | rerun pending | rerun pending | higher for RPS, lower for p50/p99/p999 | rerun pending | rerun pending | rerun pending | rerun pending |
| h1_tail_vs_incumbents concurrency=1 | `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) | `hyper` (`benches/http/h1_tail_vs_incumbents.rs:303`) | rerun pending | rerun pending | rerun pending | higher for RPS, lower for percentiles | rerun pending | rerun pending | rerun pending | rerun pending |
| h1_tail_vs_incumbents concurrency=10 | `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) | `hyper` (`benches/http/h1_tail_vs_incumbents.rs:303`) | rerun pending | rerun pending | rerun pending | higher for RPS, lower for percentiles | rerun pending | rerun pending | rerun pending | rerun pending |
| h1_tail_vs_incumbents concurrency=100 | `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) | `hyper` (`benches/http/h1_tail_vs_incumbents.rs:303`) | rerun pending | rerun pending | rerun pending | higher for RPS, lower for percentiles | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_vs_incumbents concurrency=1 | `proxima_native` (`benches/http/h2_tail_vs_incumbents.rs:287`) | `hyper` (`benches/http/h2_tail_vs_incumbents.rs:288`) | rerun pending | rerun pending | rerun pending | higher for RPS, lower for percentiles | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_vs_incumbents concurrency=10 | `proxima_native` (`benches/http/h2_tail_vs_incumbents.rs:287`) | `hyper` (`benches/http/h2_tail_vs_incumbents.rs:288`) | rerun pending | rerun pending | rerun pending | higher for RPS, lower for percentiles | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_vs_incumbents concurrency=100 | `proxima_native` (`benches/http/h2_tail_vs_incumbents.rs:287`) | `hyper` (`benches/http/h2_tail_vs_incumbents.rs:288`) | rerun pending | rerun pending | rerun pending | higher for RPS, lower for percentiles | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_scaling streams=1, default tokio | `proxima_native_default_tokio` (`benches/http/h2_tail_scaling.rs:338`) | `hyper_default_tokio` (`benches/http/h2_tail_scaling.rs:356`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_scaling streams=1, per-core runtime | `proxima_native_per_core` (`benches/http/h2_tail_scaling.rs:347`) | `hyper_default_tokio` (`benches/http/h2_tail_scaling.rs:356`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_scaling streams=10, default tokio | `proxima_native_default_tokio` (`benches/http/h2_tail_scaling.rs:338`) | `hyper_default_tokio` (`benches/http/h2_tail_scaling.rs:356`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_scaling streams=10, per-core runtime | `proxima_native_per_core` (`benches/http/h2_tail_scaling.rs:347`) | `hyper_default_tokio` (`benches/http/h2_tail_scaling.rs:356`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_scaling streams=100, default tokio | `proxima_native_default_tokio` (`benches/http/h2_tail_scaling.rs:338`) | `hyper_default_tokio` (`benches/http/h2_tail_scaling.rs:356`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_scaling streams=100, per-core runtime | `proxima_native_per_core` (`benches/http/h2_tail_scaling.rs:347`) | `hyper_default_tokio` (`benches/http/h2_tail_scaling.rs:356`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_multi_conn connections=1, default tokio (p50, p99, p999) | `proxima_native_default_tokio` (`benches/http/h2_tail_multi_conn.rs:459`) | `hyper_default_tokio` (`benches/http/h2_tail_multi_conn.rs:478`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_multi_conn connections=1, per-core runtime (p50, p99, p999) | `proxima_native_per_core` (`benches/http/h2_tail_multi_conn.rs:469`) | `hyper_default_tokio` (`benches/http/h2_tail_multi_conn.rs:478`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_multi_conn connections=4, default tokio (p50, p99, p999) | `proxima_native_default_tokio` (`benches/http/h2_tail_multi_conn.rs:459`) | `hyper_default_tokio` (`benches/http/h2_tail_multi_conn.rs:478`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_multi_conn connections=4, per-core runtime (p50, p99, p999) | `proxima_native_per_core` (`benches/http/h2_tail_multi_conn.rs:469`) | `hyper_default_tokio` (`benches/http/h2_tail_multi_conn.rs:478`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_multi_conn connections=16, default tokio (p50, p99, p999) | `proxima_native_default_tokio` (`benches/http/h2_tail_multi_conn.rs:459`) | `hyper_default_tokio` (`benches/http/h2_tail_multi_conn.rs:478`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_multi_conn connections=16, per-core runtime (p50, p99, p999) | `proxima_native_per_core` (`benches/http/h2_tail_multi_conn.rs:469`) | `hyper_default_tokio` (`benches/http/h2_tail_multi_conn.rs:478`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_multi_conn connections=64, default tokio (p50, p99, p999) | `proxima_native_default_tokio` (`benches/http/h2_tail_multi_conn.rs:459`) | `hyper_default_tokio` (`benches/http/h2_tail_multi_conn.rs:478`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_tail_multi_conn connections=64, per-core runtime (p50, p99, p999) | `proxima_native_per_core` (`benches/http/h2_tail_multi_conn.rs:469`) | `hyper_default_tokio` (`benches/http/h2_tail_multi_conn.rs:478`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_per_core_vs_hyper_pingora, per request | `proxima_native_per_core` (`benches/h2_runtime_swap.rs:410`) | `hyper_default_tokio` (`benches/h2_runtime_swap.rs:419`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_load_5way, per request, proxima on prime | `proxima_on_prime` (`benches/h2_runtime_swap.rs:498`) | `tokio_hyper` (`benches/h2_runtime_swap.rs:464`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_load_5way, per request, proxima on tokio | `proxima_on_tokio` (`benches/h2_runtime_swap.rs:474`) | `tokio_hyper` (`benches/h2_runtime_swap.rs:464`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_load_5way, per request, proxima on flume | `proxima_on_flume` (`benches/h2_runtime_swap.rs:485`) | `tokio_hyper` (`benches/h2_runtime_swap.rs:464`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2 allocations per request, native codec | `proxima_native` (`benches/http/h2_native_vs_h2_crate_alloc.rs:275`) | `hyper_http2` (`benches/http/h2_native_vs_h2_crate_alloc.rs:276`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2 bytes per request, native codec | `proxima_native` (`benches/http/h2_native_vs_h2_crate_alloc.rs:275`) | `hyper_http2` (`benches/http/h2_native_vs_h2_crate_alloc.rs:276`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2 allocations per request, `h2` crate server | `proxima_h2_crate` (`benches/http/h2_native_vs_h2_crate_alloc.rs:274`) | `hyper_http2` (`benches/http/h2_native_vs_h2_crate_alloc.rs:276`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2 bytes per request, `h2` crate server | `proxima_h2_crate` (`benches/http/h2_native_vs_h2_crate_alloc.rs:274`) | `hyper_http2` (`benches/http/h2_native_vs_h2_crate_alloc.rs:276`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_single_stream, default tokio | `proxima_default_tokio` (`benches/bench_compat_libraries.rs:633`) | `hyper_default_tokio` (`benches/bench_compat_libraries.rs:609`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_single_stream, current thread | `proxima_current_thread` (`benches/bench_compat_libraries.rs:640`) | `hyper_current_thread` (`benches/bench_compat_libraries.rs:613`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_single_stream, prime compat | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:647`) | `hyper_prime_compat` (`benches/bench_compat_libraries.rs:617`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_h2_fanin, default tokio | `proxima_default_tokio` (`benches/bench_compat_libraries.rs:721`) | `hyper_default_tokio` (`benches/bench_compat_libraries.rs:697`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_h2_fanin, current thread | `proxima_current_thread` (`benches/bench_compat_libraries.rs:728`) | `hyper_current_thread` (`benches/bench_compat_libraries.rs:701`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_h2_fanin, prime compat | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:735`) | `hyper_prime_compat` (`benches/bench_compat_libraries.rs:705`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_multicore_fanin, multi-thread | `proxima_multi_thread` (`benches/bench_compat_libraries.rs:1208`) | `hyper_multi_thread` (`benches/bench_compat_libraries.rs:1184`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_multicore_fanin, per core | `proxima_per_core` (`benches/bench_compat_libraries.rs:1215`) | `hyper_per_core` (`benches/bench_compat_libraries.rs:1188`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_multicore_fanin, prime compat | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:1222`) | `hyper_prime_compat` (`benches/bench_compat_libraries.rs:1192`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_multicore_fanin_reuseport, per core | `proxima_reuseport_per_core` (`benches/bench_compat_libraries.rs:1604`) | `hyper_reuseport_per_core` (`benches/bench_compat_libraries.rs:1590`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_multicore_fanin_reuseport, prime compat | `proxima_reuseport_prime_compat` (`benches/bench_compat_libraries.rs:1608`) | `hyper_reuseport_prime_compat` (`benches/bench_compat_libraries.rs:1592`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h1_client_e2e (client, one row per body size label), collect_all | `composition:collect_all/prime_H1ClientUpstream` (`proxima-http/benches/bench_h1_client_compare.rs:296`) | `design-favors:incumbent/hyper_SharedHttpClient` (`proxima-http/benches/bench_h1_client_compare.rs:220`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h1_client_e2e (client, one row per body size label), drain_framing | `composition:drain_framing/prime_H1ClientUpstream` (`proxima-http/benches/bench_h1_client_compare.rs:331`) | `design-favors:incumbent/hyper_SharedHttpClient` (`proxima-http/benches/bench_h1_client_compare.rs:220`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |

## Run it

Wrapper: runs `h1_vs_hyper`, `h2_vs_hyper`, `h1_streaming` and `h2_streaming_responses`, the four workloads in its header comment (`scripts/bench-vs-hyper.sh:10-13`), writes `RESULTS_bench-vs-hyper_<platform>.md` in `benches` (`:42`) and stamps a provenance block (UTC date, machine, load average, commit, rustc) into it (`:117`, `scripts/_bench-common.sh:202-235`). That block fills the date, machine and commit cells. `TRIALS=5` gives 5-trial medians (`scripts/bench-vs-hyper.sh:19`, `:35`) and fills the runs cell. Criterion output is read from `${CARGO_TARGET_DIR:-target}/criterion` (`:43`). The results parse reads the criterion groups `h1_end_to_end`, `h2_end_to_end_warm` and `h1_streaming_vs_hyper`, each passed to `criterion_rows` (`:144`, `:152`, `:162`); the h1 streaming p50, p99 and p999 and the phased tail for the `hyper::http1 streaming` and `proxima::Connection streaming` arms come from the per-bench log under the script's `LOGS_DIR` (`:44`, `:161`, `:167-178`). `h2_streaming_responses` runs through `run_bench` (`:186`) and has no criterion parse: its HDR lines are read from that bench's log (`:188`) into a table and a phased tail for the arms `proxima_native (default tokio)`, `hyper (default tokio)` and `pingora (default tokio)` (`:189-213`).

```sh
TRIALS=5 scripts/bench-vs-hyper.sh
```

The script passes `http1,http2,tcp,runtime-tokio,runtime-prime-full,tls,http-hyper` (`scripts/bench-vs-hyper.sh:34`). Its comment at `:27-33` records that an earlier `|| true` swallowed a missing-feature error. A failed bench is now recorded by `run_bench_logged` (`scripts/_bench-common.sh:178-187`) and the script exits 1 at the end through `report_bench_failures` (`scripts/bench-vs-hyper.sh:218`; `scripts/_bench-common.sh:189-196`), but the results file is still written first, so when a results cell stays `pending`, read the per-bench log under `LOGS_DIR`.

Rows the wrapper does not run, from the repo root:

| rows | command | required-features |
|---|---|---|
| `h1_vs_pingora_loopback` hyper arm | `cargo bench --bench h1_vs_pingora --features http-hyper` | `./Cargo.toml:1491` |
| `h2_vs_pingora_warm` hyper arm | `cargo bench --bench h2_vs_pingora --features http2,tls,http-hyper` | `./Cargo.toml:1348` |
| `h1_tail_vs_incumbents` | `cargo bench --bench h1_tail_vs_incumbents --features http-hyper` | `./Cargo.toml:1497` |
| `h2_tail_vs_incumbents` | `cargo bench --bench h2_tail_vs_incumbents --features http2,tls,http-hyper` | `./Cargo.toml:1355` |
| `h2_tail_scaling` | `cargo bench --bench h2_tail_scaling --features http2,runtime-tokio,http-hyper` | `./Cargo.toml:1397` |
| `h2_tail_multi_conn` | `cargo bench --bench h2_tail_multi_conn --features http2,runtime-tokio,http-hyper` | `./Cargo.toml:1403` |
| `h2_per_core_vs_hyper_pingora`, `h2_load_5way` | `cargo bench --bench h2_runtime_swap --features http2,runtime-tokio,runtime-prime-executor,runtime-prime-inbox-alloc,runtime-prime-reactor,runtime-prime-bgpool,http-hyper` | `./Cargo.toml:1391` |
| `h2_native_vs_h2_crate_alloc` (allocations and bytes per request) | `cargo bench --bench h2_native_vs_h2_crate_alloc --features http2,tokio,http-hyper` | `./Cargo.toml:1385` |
| `compat_libs_*` | `scripts/bench-tokio-compat.sh` (no `TRIALS` support; its provenance block fills date, machine and commit; its results file parses `compat_libs_single_stream`, `compat_libs_h2_fanin` and `compat_libs_multicore_fanin` only, `scripts/bench-tokio-compat.sh:76-131`, so the `_reuseport` rows come from the criterion output) or `cargo bench --bench bench_compat_libraries --features runtime-tokio,runtime-prime-executor,runtime-prime-inbox-alloc,runtime-prime-reactor,runtime-prime-bgpool,prime-tokio-compat,http2,tcp,http1` | `./Cargo.toml:1268` |
| `h1_client_e2e` (prime h1 client against hyper `SharedHttpClient`, `proxima-http/benches/bench_h1_client_compare.rs:8-18`) | `cargo bench -p proxima-http --bench bench_h1_client_compare --features http1,http1-stream-client` | `proxima-http/Cargo.toml:266` |

None of these has a `TRIALS` mode except through the wrapper; for them the runs cell is the number of invocations, or the criterion sample count the run reports.

## Gaps

Benches or arms that do not exist yet, and what would close each.

| missing | closes it |
|---|---|
| `h1_streaming` has a hyper arm only in the group `h1_streaming_vs_hyper` (`benches/http/h1_streaming.rs:194`); the groups `h1_buffered_*` and `h1_streaming_*` (`:84,116`) are proxima only | add hyper arms to those groups, or state they are internal |
| `network_throughput` measures proxima only (`benches/network_throughput.rs:11-16`) | add a hyper-server arm driven by the same hyper client |
| no h1 allocation or bytes-per-request arm against hyper: `h2_native_vs_h2_crate_alloc` is the only allocation bench in this table | an h1 counterpart of that bench |
| `bench_h1_client_compare` has no wrapper script and no `TRIALS` mode | add it to a `scripts/bench-*.sh` wrapper |
| `bench_compat_libraries` is run by `scripts/bench-tokio-compat.sh`, not by `scripts/bench-vs-hyper.sh`, and neither reads `TRIALS` for it | add its hyper pairs to the hyper wrapper's parse |
| the h1 tail benches sweep concurrency 1, 10 and 100 only (`benches/http/h1_tail_vs_incumbents.rs:297`); there is no hyper arm in a sweep above 100 connections per core | extend the concurrency list in `h1_tail_vs_incumbents` |

## Where the designs differ

| axis | proxima | hyper |
|---|---|---|
| layering | sans-IO codecs in `proxima-protocols` (`http1_codec`, `http2_codec`), futures-io drivers in `proxima-http` (`proxima-http/Cargo.toml:103-113`) | one crate; h2 delegated to the `h2` crate (`hyper-1.11.0/Cargo.toml:94-99`) |
| h2 loop | one task per connection; a hand-rolled biased poll replaces `tokio::select!` (`proxima-http/src/http2/server.rs:18-29,108-110`) | connection task inside `h2`; internals: upstream docs, not verified here |
| h1 request path | `Connection` state machine, zero-copy parse into the connection buffer, per-connection bump arena (`proxima-http/src/http1/serve.rs:195-198`) | internals: upstream docs, not verified here |
| runtime | chosen by the caller; prime is the default build, tokio is opt-in (`./Cargo.toml:531-543`) | chosen by the caller through `hyper::rt` |
| dispatch | each h2 stream is one `Pipe::call` (`proxima-http/src/http2/server.rs:120-122`) | upstream docs, not verified here |
