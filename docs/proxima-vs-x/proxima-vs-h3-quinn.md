# proxima vs h3, h3-quinn and quinn

Counterpart of the `h3` + `h3-quinn` + `quinn` stack: proxima's native sans-IO
QUIC (`proxima-protocols::quic`), HTTP/3 + QPACK (`proxima-protocols::http3_codec`)
and the `proxima-quic` facade. proxima still ships the quinn path behind
`http3-quinn-compat` as the comparison baseline. This page holds no recorded
number: every Measured cell is `rerun pending` until the commands under Run it
are run at a known commit.

## Answer table

Incumbent versions from `Cargo.lock`: h3 0.0.8 (`./Cargo.lock:2075-2076`), h3-quinn 0.0.10
(`./Cargo.lock:2089-2090`), quinn 0.11.11 (`./Cargo.lock:5570-5571`), quinn-proto 0.11.16
(`./Cargo.lock:5591-5592`). Registry copies under `<cargo registry src>/*/`. Workspace
requirements: `./Cargo.toml:170,171,210`.

| question | proxima | incumbent |
|---|---|---|
| is native h3 faster than quinn | no current number. The head-to-head arm exists: `H3NativeUpstream` against quinn's `Http3Upstream` on one native listener, `benches/h3_native_vs_quinn.rs:104-107` | quinn `Http3Upstream` arm, `h3_native_vs_quinn.rs:40,105` |
| is the `Http3Upstream` wrapper free over raw h3 | no current number. `bench_h3_upstream` times `Http3Upstream::call` against a direct `h3` `send_request` on the same connection, `benches/bench_h3_upstream.rs:19-26` | direct `h3` `send_request`, `bench_h3_upstream.rs:22-26` |
| is the QUIC codec faster than quinn-proto | no current number. `quic_bench_c1_varint`, `quic_bench_c2_packet_header` and `quic_bench_c15_newreno` carry a `quinn_proto` arm, `proxima-protocols/benches/quic_bench_c1_varint.rs:15,68`, `quic_bench_c2_packet_header.rs:14,76`, `quic_bench_c15_newreno.rs:29,134` | `quinn_proto::VarInt`, `PartialDecode`, `congestion::NewReno` |
| default build | `http3` = `quic-native` + `proxima-http/http3-native`, `./Cargo.toml:620`; listed in `default` (`./Cargo.toml:531`, entry `:544`) | n/a |
| can I still use quinn | yes: `quic` (`./Cargo.toml:969`), `quinn-compat = ["quic"]` (`:976`), `http3-quinn-compat` (`:980`); `proxima-quic` feature `quinn-compat` (`proxima-quic/Cargo.toml:31`) | n/a |
| QUIC state machine | sans-IO, "No `async`. No `tokio`. No `std::net`", `proxima-protocols/src/quic/mod.rs:1-7` | quinn-proto 0.11.16: "fully deterministic ... no networking code", `quinn-proto-0.11.16/src/lib.rs:3-4`; `Endpoint::handle` `quinn-proto-0.11.16/src/endpoint.rs:146`, `Connection::poll_transmit` `quinn-proto-0.11.16/src/connection/mod.rs:452` |
| socket and runtime | `proxima-quic` facade over a UDP socket, `poll_*` methods, prime in production, tokio behind `tokio-compat`, `proxima-quic/src/native.rs:1-14`; `proxima-quic/Cargo.toml:25-27` | quinn 0.11.11 defaults to `runtime-tokio` plus `rustls-ring`, `quinn-0.11.11/Cargo.toml:54-60` |
| HTTP/3 layer | `proxima-protocols/src/http3_codec/` (frame, QPACK, client, server), sans-IO, `http3_codec/mod.rs:1-11`, no `async` (`:7`) | h3 0.0.8, "An async HTTP/3 implementation", `h3-0.0.8/Cargo.toml:27` |
| glue to QUIC | in-tree: `proxima-http` features `http3-native`, `proxima-http/Cargo.toml:178-182` | h3-quinn 0.0.10, "QUIC transport implementation based on Quinn", `h3-quinn-0.0.10/Cargo.toml:24` |
| quinn-compat needs tokio | yes, `quic` requires `tokio` (`./Cargo.toml:969`) | quinn requires `runtime-tokio` for the proxima build (`./Cargo.toml:352`) |
| `no_std` | codec leaves are tier-3 per the module docs, `quic/mod.rs:12,54-56`, `http3_codec/mod.rs:12,34-36` | not verified here |
| optional deps in root crate | `quinn` `./Cargo.toml:352`, `h3` `:384`, `quinn-proto` `:385`, `h3-quinn` `:386` | n/a |

## Measured

No number on this page comes from an old run. Every cell is `rerun pending`
until the commands under Run it are run at a known commit; the row then carries
the date, machine, commit and run count of that run. Ratio is proxima over
incumbent. Lower is better in every time row. Each arm cite is the `file:line`
of the proxima arm and the incumbent arm.

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| h3 client, WARM, one reused connection: `H3NativeUpstream` / quinn `Http3Upstream`: `native_warm` (`benches/h3_native_vs_quinn.rs:104`) / `quinn_warm` (`:105`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h3 client, COLD, fresh upstream per call (`h3_native_vs_quinn.rs:106` / `:107`); the bench says COLD is "NOT a verdict" (`:127`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `Http3Upstream::call` / direct `h3` `send_request`, both on quinn (`benches/bench_h3_upstream.rs:230` / `:303`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| varint single encode (`proxima-protocols/benches/quic_bench_c1_varint.rs:56` / `:68`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| varint single decode (`quic_bench_c1_varint.rs:93` / `:104`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| varint stream encode (`quic_bench_c1_varint.rs:125` / `:143`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| varint stream decode (`quic_bench_c1_varint.rs:180` / `:197`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| varint truncated-input reject (`quic_bench_c1_varint.rs:220` / `:226`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| packet header parse, Initial (`quic_bench_c2_packet_header.rs:70` / `:76`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| packet header parse, Short (`quic_bench_c2_packet_header.rs:101` / `:108`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| packet header encode Initial and Retry round trip, proxima only (`quic_bench_c2_packet_header.rs:141,170`) | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| NewReno on_sent x1000 (`quic_bench_c15_newreno.rs:118` / `:134`), group `c15_compare_on_sent_1000` (`:115`); quinn's `on_sent` is a no-op, so the arms do different work (`:130-132`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| NewReno single loss event (`quic_bench_c15_newreno.rs:153` / `:169`), group `c15_compare_loss_event_single` (`:151`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| NewReno send budget vs `Controller::window`: `proxima_send_budget` (`quic_bench_c15_newreno.rs:188`) / `quinn_proto_window` (`:199`), group `c15_compare_window` (`:186`); quinn's window has no in-flight tracking (`:196-197`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h3 listener on warm connection under two runtimes, proxima only (`benches/h3_runtime_swap.rs:194`) | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h3 tail latency by concurrency, proxima only (`benches/http/h3_tail_scaling.rs:70`; the file says "proxima-only", `:12`) | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h3 tail latency by connection count, proxima only (`benches/http/h3_tail_multi_conn.rs:76`) | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |

The `h3_native_vs_quinn` arms are manual-timing (not criterion), so their run
count is set by the bench's own `WARM` and `COLD` constants
(`benches/h3_native_vs_quinn.rs:50-51`). The command for each row is under
Run it.

## Run it

```
cd <repo root>
cargo bench --bench h3_native_vs_quinn  --features h3-native-upstream,h3-upstream
cargo bench --bench bench_h3_upstream   --features h3-upstream
cargo bench --bench h3_runtime_swap     --features http3,runtime-tokio,http3-quinn-compat
cargo bench --bench h3_tail_scaling     --features http3,runtime-tokio,http3-quinn-compat
cargo bench --bench h3_tail_multi_conn  --features http3,runtime-tokio,http3-quinn-compat
cargo bench -p proxima-protocols --bench quic_bench_c1_varint --features quic
cargo bench -p proxima-protocols --bench quic_bench_c2_packet_header --features quic
cargo bench -p proxima-protocols --bench quic_bench_c15_newreno --features quic
```

Features are each bench's `required-features` in `Cargo.toml`:
`./Cargo.toml:1448-1451` (`h3_native_vs_quinn`), `:1193-1195` (`bench_h3_upstream`), `:1430-1433`
(`h3_runtime_swap`), `:1436-1439` (`h3_tail_scaling`), `:1442-1445` (`h3_tail_multi_conn`);
`proxima-protocols/Cargo.toml:582` (`quic_bench_c1_varint`), `:587`
(`quic_bench_c2_packet_header`) and `:642` (`quic_bench_c15_newreno`).
Notes:

- `h3_native_vs_quinn` is a manual-timing bench, not criterion; it prints a
  WARM section (headline) and a COLD section (informational, "NOT a verdict"),
  `benches/h3_native_vs_quinn.rs:112,127`. Its header says to run it on the Linux
  bench host, not on a Mac (`:19`).
- CI invokes it as `cargo bench --no-default-features --features
  h3-native-upstream,h3-upstream --bench h3_native_vs_quinn`,
  `.github/workflows/proxima-http-incumbents.yml:62`. The workflow's header
  says it was registered but ran in no workflow before (`:3-7`). No artifact
  from that workflow is in the tree.
- Output goes to stdout (manual benches) or `target/criterion/`. No model or
  GPU is involved, so `scripts/guard-run.sh` is not required.
- Not run in this pass.

## Gaps

| missing comparison | artifact that closes it |
|---|---|
| native vs quinn h3 server, throughput and tail | a bench or harness arm that serves the same workload from `H3ListenProtocol` (quinn, behind `http3-quinn-compat`) and from the native listener. |
| native vs `h3` QPACK and frame codec | rows C32-C34 are `pending` (`perf-targets.md:109-111`); needs a bench calling `h3::qpack` and `h3::proto::frame` |
| native vs quinn memory | no RSS or allocation arm exists for h3; h2 has `h2_native_vs_h2_crate_alloc` as a model |

## Where the designs differ

| aspect | proxima | quinn stack |
|---|---|---|
| layering | QUIC, h3, and the socket facade are three layers; the first two take bytes and a clock and return events, `quic/mod.rs:5-8`, `http3_codec/mod.rs:6-8`, `proxima-quic/src/native.rs:7-14` | quinn-proto is the deterministic core; quinn adds tokio sockets; h3 adds HTTP/3 over a transport trait; h3-quinn adapts the two (descriptions above) |
| runtime | executor-agnostic `poll_*` facade, prime in production, tokio only through `tokio-compat`, `proxima-quic/src/native.rs:3-5`, `proxima-quic/Cargo.toml:25-27` | tokio only in the proxima build (`./Cargo.toml:352`) |
| TLS | `quic-tls-rustls` feature of `proxima-protocols`, `proxima-http/Cargo.toml:180` | `rustls-aws-lc-rs` feature in proxima's quinn dependency, `./Cargo.toml:352` |
| coexistence | both h3 backends compile side by side behind `http3-quinn-compat` ("selectable side-by-side", `./Cargo.toml:846-849`); `proxima-quic` keeps `quinn-compat` "until the Phase D2 cutover", `proxima-quic/Cargo.toml:28-31` | n/a |
| allocation policy | hot-path budget tracked per module, `docs/proxima-quic/alloc-budget.md`; gate "0 per alloc-budget.md", `perf-targets.md:22` | not verified here |
| interop edge | native h3 server rejects `h2load-h3` unless `--h3` is passed (nginx and curl accept it), `2026-07-01-incumbent-matrix.md:201` | n/a |
