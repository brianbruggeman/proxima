# proxima vs httparse

httparse is not an alternative to proxima's h1 codec. It is inside it. The
request-head and response-head parse in `proxima-protocols` calls
`httparse::Request::parse` and `httparse::Response::parse`. What proxima adds
is the resource budget, the body decoder, the response writer and the
connection state machine around it.

## Answer table

Incumbent version: httparse 1.10.1 (`./Cargo.lock:2297-2298`; registry copy
`<cargo registry src>/*/httparse-1.10.1/`).

| question | proxima | httparse 1.10.1 |
|---|---|---|
| can I pick one over the other | no. choosing proxima's h1 codec also compiles httparse: `http1_codec` includes `dep:httparse`, `proxima-protocols/Cargo.toml:225` | httparse is the parser inside the codec, `h1.rs:1-5` |
| which is faster | not measured. no run of the bare-httparse arm exists, so proxima's wrapper cost is unknown (see Measured) | not measured |
| what is it | sans-IO h1 codec: head parse, body framing, response writer, connection FSM, `proxima-protocols/src/http1_codec/h1.rs:1-23` | "A push library for parsing HTTP/1.x requests and responses", `src/lib.rs:11` |
| does proxima have its own head parser | no. `parse_head_with_limits` calls `httparse::Request::parse`, `h1.rs:241-243`; the streaming variant does the same, `h1.rs:283-288` | n/a |
| response head | wraps `httparse::Response::parse`, `proxima-protocols/src/http1_codec/h1_client.rs:121-124` | `Response::parse`, `httparse-1.10.1/src/lib.rs:630` |
| `no_std` | `proxima-protocols` is `no_std` unless `std`, `proxima-protocols/src/lib.rs:27`; `http1_codec` feature pulls `dep:httparse`, `proxima-protocols/Cargo.toml:225` | `no_std` unless feature `std` (default on), `httparse-1.10.1/src/lib.rs:1`; `[features]` `default = ["std"]`, `httparse-1.10.1/Cargo.toml:40-42` |
| SIMD | inherited, none of proxima's own | SSE4.2 / AVX2 / NEON / SWAR modules, `src/simd/{sse42,avx2,neon,swar}.rs`; vectored matchers called at `httparse-1.10.1/src/lib.rs:913,1141,1201` |
| limits | `ParserLimits`: method 16 B, path 8192 B, header line 8192 B, 100 headers, `h1.rs:204-220`; checked after parse in `check_limits`, `h1.rs:326-353` | header count is the length of the caller's slice; no byte caps; proxima's own differential example records the three divergences, `examples/differential/main.rs:163,171,179` |
| header storage | stack `[EMPTY_HEADER; 100]` in the streaming path, headers surfaced via callback, `h1.rs:283-300` | caller-supplied `&mut [Header]`, `httparse-1.10.1/src/lib.rs:466,472` |
| error type | own `ParseError` (9 variants) mapped from `httparse::Error`, enum `h1.rs:161-171`, mapping `h1.rs:191-201` | `httparse::Error` |
| dependency edges | `proxima-protocols` (optional, `proxima-protocols/Cargo.toml:29`), `proxima-http` (`proxima-http/Cargo.toml:30`), root crate (`./Cargo.toml:340`) | n/a |

## Where httparse is called

| crate | declares httparse | calls it |
|---|---|---|
| `proxima-protocols` | `proxima-protocols/Cargo.toml:29` (optional, via feature `http1_codec`, `:225`) | yes: `h1.rs:241-243`, `h1.rs:283-288`, `h1_client.rs:121-124` |
| `proxima-http` | `proxima-http/Cargo.toml:30` (required, feature `std`) | no call site. `grep httparse` over `proxima-http/` returns only the Cargo.toml line. Re-exports the protocols module instead, `proxima-http/src/http1/mod.rs:22` |
| root crate (`proxima`) | `./Cargo.toml:340` (required; comment at `:336-339` says "we do NOT reimplement what it does"); workspace entry `./Cargo.toml:182` is `default-features = false` | no call in `src/`. Its only direct call is the `differential` example, `examples/differential/main.rs:187-192`, registered at `./Cargo.toml:1760-1762` |

`grep -rln 'httparse::' --include='*.rs'` over the repo (excluding `target/`,
`.wt/`, `.claude/`) finds four files: `h1.rs`, `h1_client.rs`, the `differential`
example, and `proxima-protocols/benches/bench_http1_codec_trait.rs` (`:83-85`).

Consequence: `proxima-http` has no call site, so its dependency line is not
needed for its own code. Its only visible effect is `features = ["std"]`
(`proxima-http/Cargo.toml:30`) on top of the workspace's
`default-features = false` (`./Cargo.toml:182`); httparse's `std` feature is the
one in `httparse-1.10.1/src/lib.rs:1`. The root line serves the `differential` example. Whether
dropping either builds was not tried (no builds in this pass).

## Measured

No number on this page comes from an old run. Every cell is `rerun pending`
until the command under the table is run at a known commit; the row then
carries the date, machine, commit and run count of that run. Lower is better
in every row (time per parse). Each bench-arm cite is `file:line` of the arm.

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `concrete` (`proxima-protocols/benches/bench_http1_codec_trait.rs:56`) / `httparse` (`:79`), 6, 30 and 80 headers (`:51`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `trait` (`bench_http1_codec_trait.rs:68`) / `httparse` (`:79`), 6, 30 and 80 headers | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `h1_parse_head/small_get_5_headers` (`benches/http/h1_dispatch.rs:50,53`) / no httparse arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `h1_connection_round_trip_no_body/get_then_200_ok` (`h1_dispatch.rs:69,73`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `h1_connection_round_trip_post_with_body` (`h1_dispatch.rs:106,111`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |

The `h1_dispatch` rows time proxima's wrapper plus httparse together. They
cannot be split into "httparse cost" and "proxima cost"; only the `httparse`
arm of `bench_http1_codec_trait` can. The command that fills every row is under
Run it.


## Run it

```
cd <repo root>
cargo bench -p proxima-protocols --bench bench_http1_codec_trait --features http1_codec-codec-trait
cargo bench --bench h1_dispatch
```

- `bench_http1_codec_trait` needs `http1_codec-codec-trait`
  (`proxima-protocols/Cargo.toml:506-508`). Criterion output lands in
  `target/criterion/`.
- `h1_dispatch` (`./Cargo.toml:1303-1306`) lists no `required-features`. It
  times `parse_head`, then a full `Connection` round trip with and without a
  body (`benches/http/h1_dispatch.rs:11-19`).
- Equivalent in one place: `docs/bench_baselines.md:243,246-252` loops the same
  `--bench` names.

Not run in this pass. `-p proxima-protocols` selects the crate that owns the
bench; the root crate has no `bench_http1_codec_trait` target.

## Gaps

| missing comparison | artifact that closes it |
|---|---|
| response-head overhead | an arm in the same bench calling `httparse::Response::parse` against `h1_client.rs:111-149`. No such arm exists |
| httparse SIMD effect inside proxima | a run with `-C target_cpu=native` versus default, per httparse's own guidance (`src/lib.rs:18-26`). Not in any bench script |

## Where the designs differ

| aspect | proxima | httparse |
|---|---|---|
| scope | parse is one layer. Body decode (`h1_body`), response writer (`h1_response`), connection FSM (`h1_connection`) are proxima's own, `h1.rs:16-22` | head parse only |
| resource limits | byte caps and header-count cap enforced after a complete parse, `h1.rs:326-353` | none |
| partial input | maps `httparse::Status::Partial` to `Status::Partial` / `StreamingStatus::Partial`, `h1.rs:242,287` | returns `Status::Partial` |
| lifetimes | re-slices httparse's `&str` fields back to the input buffer's lifetime so results outlive the `Request`, `h1.rs:314-324` | borrows from the buffer and the header slice |
| allocation | `RequestHead.headers` is a `SmallVec` with inline cap `sized::HEADER_INLINE_CAP`; heap only past that, `h1.rs:101`. Streaming path allocates nothing | none |
| response head allocation | collects headers into a `Vec<Header>` per response, `h1_client.rs:135-139`, unlike the request streaming path | none |
| header scratch | 100 slots on the stack per call, `h1.rs:32,283` | caller's choice |
