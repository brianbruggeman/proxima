# client-url-bytes

status: proposed, card PROXIMA-52
owner: brian / universal Client
created: 2026-12-03
direction (owner, verbatim): "http(...) really ought to take a static str, not just String and maybe an Into<...>"; "however that works out with the fluent, though. as a builder, strings really ought to be transformed into bytes asap"

## problem

`Client::http(url)` and the fluent `ClientBuilder` axis methods (`.http`, `.https`, `.grpc`, `.kafka` .. `.pgwire`, `.proxy`) take `impl Into<String>` and write `Value::String` into a serde_json spec (`src/client/handle.rs:143-146`, `src/client/protocol.rs:182-188`, `src/client/transport.rs:87-89`). The URL stays a string through `load` and `canonical_http`, which copies it into a `url` key (`src/load.rs:701-718`), into the factory, which clones the whole spec and deserializes it (`proxima-http/src/http1/prime_upstream.rs:57`, `:76`), and it is first parsed on the client's first request (`Url::parse`, `proxima-http/src/http1/prime_upstream.rs:131`). So a `&'static str` URL is copied at the call, and `build()` accepts a malformed URL that only fails at the first send.

The per-request half of the same direction (method, path, headers and query on the fluent `RequestBuilder`) is PROXIMA-51.

## refutation condition

Any one of these refutes the contract: `Client::http` or `ClientBuilder::build` returns `Ok` for a URL the prime factory refuses; a `&'static str` URL is copied before it is parsed; the URL is parsed more than once per client.

## requirements

| id | requirement | testable in isolation |
|---|---|---|
| R1 | Every URL/DSN-taking builder method accepts `&'static str`, `String` and `Bytes` without copying the bytes at the call. | yes: a pointer-equality test on the stored bytes of a static str |
| R2 | The URL is parsed at the call; a parse failure is returned by `Client::http` / `ClientBuilder::build`, with the same message the factory gives today (`parse url `{url}`: {err}`), and the existing scheme refusals (`unsupported url scheme`, `.tls()` with `http://`) fire at build. | yes: build-time error tests with the existing refused inputs from `build_rejects_bare_host_without_scheme` |
| R3 | One parser decides acceptance: the builder and the factory cannot disagree on a URL. | yes: a table of accepted and refused URLs run through both |
| R4 | Specs loaded from TOML/JSON files and `Client::from_value` keep working unchanged, and out-of-crate `PipeFactory` plugins (`docs/PLUGINS.md`, `examples/plugin-skeleton`) keep compiling, unless the owner chooses option A below. | yes: the existing load and plugin tests |

## architecture

The constraint that decides the shape: the builder's only storage is the serde_json spec, and `PipeFactory::build(&self, spec: &Value, ..)` (`proxima-primitives/src/pipe/pipe_factory.rs:41-45`) is the seam every factory reads. `git grep -l 'impl .*PipeFactory for'` lists 44 files (about 35 source impls plus the public plugin docs, the plugin skeleton and two specs), so the spec value is a public plugin interface, not an internal detail.

Option A, bytes all the way: replace `serde_json::Value` at the factory seam with a spec value whose string leaves are `Bytes`, so a URL is never a `String` after the call. Satisfies R1-R3 fully; breaks R4 for every plugin, and touches every factory and the config loader. This changes a public interface, so it needs the owner's go-ahead before any code.

Option B, parse at the call, keep the spec seam (recommended first slice): the builder methods take `impl Into<Bytes>` (zero-copy for `&'static str` and `String`), parse at the call with the factory's own parser, keep the first error for `build()`, and write the spec string once at `build()`. One construction-time `String` remains per client; nothing per request. The factory's parse moves to a shared function both call, which discharges R3. `url::Url` is the factory's parser (`proxima-http/Cargo.toml:55`, optional), so the shared function lives in proxima-http beside `build_prime_upstream_with_tls` and the root crate calls it.

Open question for option B: `Url::parse` takes `&str`, so the builder must check UTF-8 on the bytes first (`core::str::from_utf8`, no copy) and report a non-UTF-8 URL as a build error.

## slices

| slice | change | validation |
|---|---|---|
| S1 | shared URL parse function in proxima-http, used by `build_prime_upstream_with_tls`; behaviour unchanged | `cargo test -p proxima-http --lib prime_upstream` (N > 0) |
| S2 | `Client::http`, `http_discard`, `ClientBuilder` `.http`/`.https`/`.proxy` take `impl Into<Bytes>`, parse at the call, error at `build()` | `cargo test -p proxima-lib --lib client::` plus R1/R2/R3 tests; `cargo test -p proxima-lib --doc --features http1-native client` (N > 0) |
| S3 | the non-HTTP DSN methods (`.grpc` .. `.pgwire`) take `impl Into<Bytes>`; each protocol's own DSN parse moves to the call the same way | per-protocol upstream tests under `src/upstreams/` |
| S4 | option A, only on the owner's go-ahead | a separate spec |
