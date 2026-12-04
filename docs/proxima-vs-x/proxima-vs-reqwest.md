# proxima vs reqwest

Counterpart: proxima's outbound HTTP side, the h1, h2 and h3 clients in
proxima-http (each a `SendPipe`: request in, response out), plus the upstream
pipes the root crate registers. Incumbent: reqwest 0.13.5, read from
`<cargo registry src>/index.crates.io-1949cf8c6b5b557f/reqwest-0.13.5/`. reqwest
is a dev-dependency of proxima-http only, for one bench arm (`proxima-http/Cargo.toml:97`; locked at 0.13.5, `./Cargo.lock:5896-5897`). No library code depends on it.

reqwest owns pooling, redirects, cookies, proxies, retries and decompression in
one `Client`. proxima ships transport clients and composes policy around them
as separate pipes, so several rows below read "built elsewhere" or absent.

## Use it

The jobs people use reqwest for: GET, POST with a body and JSON, TLS roots, timeouts. Each job shows reqwest's idiomatic code, then proxima's. Where proxima has no compiled source to copy, the job is named as a gap instead of invented.

How to read the blocks. Proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation and `//!` doc-comment markers are stripped and `// ...` marks lines left out, nothing else is changed. No cargo ran for this page, so none of the commands below was run here; each is the command the file documents, or the `required-features` of its `[[example]]` / `[[test]]` entry. The reqwest snippets are the doc examples in the registry copy, with its hidden `# ` lines left out.

The one shape difference to know first: `reqwest::get(url)` takes a full URL per call. proxima's `Client` is bound to a base URL when you build it, and each request names a method and a path (`Client::http` doc, `src/client/handle.rs:141-144`; `Client::get`, `src/client/handle.rs:214`). Two hosts means two `Client`s, which is how `examples/gateway/main.rs:77,89` does it.

### GET

reqwest:

```rust
let body = reqwest::get("https://www.rust-lang.org")
    .await?
    .text()
    .await?;

println!("body = {body:?}");
```

Source: `get` (`reqwest-0.13.5/src/lib.rs:42-47`). The same page says to build and reuse a `Client` for several requests (`reqwest-0.13.5/src/lib.rs:52-54`).

proxima, from the crate's own doc example:

```rust
let client = Client::builder().http(format!("http://{bind}")).build()?;
let body = client.get("/").send().await?.text().await?;
```

Source: `client` (`src/lib.rs:74-75`); it compiles under `no_run` as a doctest and does not dial. The same call against a real loopback listener, with the status checked:

```rust
let client = Client::builder()
    .http(format!("http://{bind}"))
    .tcp()
    .build()
    .expect("client builder builds");

let root_response = client.call("GET", "/").send().await.expect("client send");
assert_eq!(root_response.status(), 200);
let root_body = root_response.text().await.expect("response text");
```

Source: `client` (`tests/e2e/listener_client_interop.rs:83-91`). Run: `cargo test --test e2e --features "macros,http-hyper,http3-quinn-compat" listener_builder_serves_what_client_builder_dials` (`./Cargo.toml:2090`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `composition:collect_all/prime_H1ClientUpstream/64b` (`proxima-http/benches/bench_h1_client_compare.rs:296`) / `design-favors:incumbent/reqwest_Client/64b` (`proxima-http/benches/bench_h1_client_compare.rs:263`); reqwest over hyper-util, `http1_only()`, `no_proxy()` | one h1 GET over loopback TCP to an echo server, keep-alive, body of 64b collected with `Response::bytes` | 8.739 µs | 17.74 µs | 0.49 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `composition:drain_framing/prime_H1ClientUpstream/64b` (`proxima-http/benches/bench_h1_client_compare.rs:331`) / `design-favors:incumbent/reqwest_Client/64b` (`proxima-http/benches/bench_h1_client_compare.rs:263`); reqwest over hyper-util | one h1 GET over loopback TCP, body of 64b; proxima drains by framing, reqwest collects | 7.966 µs | 17.74 µs | 0.45 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `composition:collect_all/prime_H1ClientUpstream/8192b` (`proxima-http/benches/bench_h1_client_compare.rs:296`) / `design-favors:incumbent/reqwest_Client/8192b` (`proxima-http/benches/bench_h1_client_compare.rs:263`); reqwest over hyper-util, `http1_only()`, `no_proxy()` | one h1 GET over loopback TCP to an echo server, keep-alive, body of 8192b collected with `Response::bytes` | 10.72 µs | 19.43 µs | 0.55 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `composition:drain_framing/prime_H1ClientUpstream/8192b` (`proxima-http/benches/bench_h1_client_compare.rs:331`) / `design-favors:incumbent/reqwest_Client/8192b` (`proxima-http/benches/bench_h1_client_compare.rs:263`); reqwest over hyper-util | one h1 GET over loopback TCP, body of 8192b; proxima drains by framing, reqwest collects | 9.204 µs | 19.43 µs | 0.47 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `composition:collect_all/prime_H1ClientUpstream/65536b` (`proxima-http/benches/bench_h1_client_compare.rs:296`) / `design-favors:incumbent/reqwest_Client/65536b` (`proxima-http/benches/bench_h1_client_compare.rs:263`); reqwest over hyper-util, `http1_only()`, `no_proxy()` | one h1 GET over loopback TCP to an echo server, keep-alive, body of 65536b collected with `Response::bytes` | 24.84 µs | 28.59 µs | 0.87 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `composition:drain_framing/prime_H1ClientUpstream/65536b` (`proxima-http/benches/bench_h1_client_compare.rs:331`) / `design-favors:incumbent/reqwest_Client/65536b` (`proxima-http/benches/bench_h1_client_compare.rs:263`); reqwest over hyper-util | one h1 GET over loopback TCP, body of 65536b; proxima drains by framing, reqwest collects | 18.67 µs | 28.59 µs | 0.65 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |

Plain `http://` only: no TLS feature is compiled in this bench (`proxima-http/benches/bench_h1_client_compare.rs:36`), so the https URL in reqwest's example is not timed. reqwest parses a URL string on every call; proxima's `Client` front is not in the timed loop.

### POST with a body, and JSON

reqwest, raw body and JSON:

```rust
let client = reqwest::Client::new();
let res = client.post("http://httpbin.org/post")
    .body("the exact body that is sent")
    .send()
    .await?;
```

```rust
let mut map = HashMap::new();
map.insert("lang", "rust");
map.insert("body", "json");

let client = reqwest::Client::new();
let res = client.post("http://httpbin.org/post")
    .json(&map)
    .send()
    .await?;
```

Source: `client` (`reqwest-0.13.5/src/lib.rs:68-72`) and `map` (`reqwest-0.13.5/src/lib.rs:118-126`). `json` is behind reqwest's `json` feature (`reqwest-0.13.5/Cargo.toml:143`).

proxima, JSON POST with a header, then the decoded response:

```rust
let request = client
    .call("POST", "/v1/chat/completions")
    .header("authorization", "Bearer sk-test")
    .json(&json!({ "model": "gpt-4o", "messages": [{ "role": "user", "content": "summarize notes.txt" }] }))
    .expect("json body");
```

Source: `request` (`src/client/handle.rs:1379-1383`). It sits in a test helper that drops the `send()` future on purpose, so it is the request half only. Run: `cargo test --lib off_worker_send_dropped_by_caller_closes_the_upstream_socket` (gated on `http-prime` and the four `runtime-prime-*` features, `src/client/handle.rs:1318-1324` and `:1406-1412`). `json` sets `content-type: application/json` if you did not (`src/client/request.rs:68-76`). The response half:

```rust
let client = proxima::Client::from_value(serde_json::json!({
    "http": "https://api.example.com",
}))?;
let resp = client.call("GET", "/v1/items").send().await?;
let body: serde_json::Value = resp.json().await?;
```

Source: `client` (`src/client/mod.rs:13-17`); a `no_run` doctest, compiled and not run. Run: `cargo test --doc` in the `proxima` crate to compile it.

Gap, POST with a raw body over HTTP: `RequestBuilder::body` exists (`src/client/request.rs:63-66`), and `.body("greeting")` is called in `examples/protocol_fleet.rs:130`, but on a memcached client, not HTTP. No in-tree example or test sends an HTTP POST with `.body(..)` through `Client`, so no snippet is shown. Missing example: an HTTP `POST` with a raw body against a listener that echoes it.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `reqwest_jobs_post_json/79b/proxima` (`benches/http/reqwest_jobs.rs:195-197`, closure `proxima_post` `:129`) / `reqwest_jobs_post_json/79b/reqwest` (`benches/http/reqwest_jobs.rs:198-202`, closure `reqwest_post` `:145`) | one POST of a 79-byte JSON body to a loopback echo server, response body read | 46.819 µs | 47.381 µs (range 37.286-59.981 µs, wider than ±15%) | 0.988 (lower is better) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |
| `reqwest_jobs_post_json/1015b/proxima` (`benches/http/reqwest_jobs.rs:195-197`) / `reqwest_jobs_post_json/1015b/reqwest` (`benches/http/reqwest_jobs.rs:198-202`) | the same POST with a 1015-byte JSON body | 47.646 µs | 61.071 µs (range 45.662-79.479 µs, wider than ±15%) | 0.780 (lower is better) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |
| `reqwest_jobs_post_json/8191b/proxima` (`benches/http/reqwest_jobs.rs:195-197`) / `reqwest_jobs_post_json/8191b/reqwest` (`benches/http/reqwest_jobs.rs:198-202`) | the same POST with an 8191-byte JSON body | 54.021 µs | 141.26 µs (range 104.83-179.92 µs, wider than ±15%) | 0.382 (lower is better) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |
| `reqwest_jobs_post_json/65521b/proxima` (`benches/http/reqwest_jobs.rs:195-197`) / `reqwest_jobs_post_json/65521b/reqwest` (`benches/http/reqwest_jobs.rs:198-202`) | the same POST with a 65521-byte JSON body | 123.03 µs | 119.09 µs | 1.03 (lower is better; proxima is slower here) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |

Both arms assert the same status, echoed content type and body before timing (`benches/http/reqwest_jobs.rs:191-192`). The bench header marks the job as favouring each side on its own path (`benches/http/reqwest_jobs.rs:167-170`). Two scope differences stay in the ratios: reqwest parses a URL string per call, and a proxima `Client` called from a tokio task hops onto the client's prime runtime and back (`benches/http/reqwest_jobs.rs:9-16`). All ratios here are from the run of 2026-12-04, i7-9700K 8 cores, Linux 7.3.5-zen1, commit 75a16b1baea. Three reqwest cells have a range wider than ±15% in this one run, so the 79-byte ratio (0.988) is within that spread and the 1015 and 8191-byte ratios carry it too. At 65521 bytes proxima is slower, by 3%, and the two ranges (122.11-124.41 µs and 117.13-121.38 µs) do not overlap.

### TLS roots

reqwest: load a PEM into a `Certificate`, then hand it to the builder. `tls_certs_merge` adds to the built-in roots and `tls_certs_only` replaces them (`reqwest-0.13.5/src/async_impl/client.rs:1877,1902`).

```rust
let mut buf = Vec::new();
File::open("my_cert.pem")?
    .read_to_end(&mut buf)?;
let cert = reqwest::Certificate::from_pem(&buf)?;
```

Source: the `Certificate::from_pem` doc example, `reqwest-0.13.5/src/tls.rs:183-186`. The doc stops at the `Certificate`; the builder call is the signature at the lines above, not a doc example.

proxima: the roots are data on a `TlsClientConfig` and the client carries them in its spec. `RootSource` (`proxima-tls/src/imp.rs:32-39`) is `Native`, `Mozilla` or `CustomOnly`. The same settings as a config value:

```rust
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
```

```rust
let configured = Client::from_value(serde_json::json!({
    "http": "https://api.example.com",
    "tls_client": {
        "root_source": "custom_only",
        "ca_bundle_paths": ["private-root.pem"]
    }
}))
.expect("client config file shape");
```

Source: `config` (`src/client/handle.rs:1644-1654`) and `configured` (`src/client/handle.rs:1661-1668`). Run: `cargo test --lib tls_client_settings_are_carried_by_the_universal_client_spec` (gated on `http-prime-deps`, `src/client/handle.rs:1641`; it is in `default`, `./Cargo.toml:554`). That test asserts the spec carries the settings; it does not dial a TLS server. The walk from `tls_client` to the verifier is `docs/tutorials/outbound-tls-roots.md`, and a misspelled custom-root path fails when the upstream is built, not on first use (same tutorial, section 2).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `reqwest_jobs_tls_roots/fresh_client_first_get/proxima` (`benches/http/reqwest_jobs.rs:364-368`) / `reqwest_jobs_tls_roots/fresh_client_first_get/reqwest` (`benches/http/reqwest_jobs.rs:369-373`) | build a client that trusts only the fixture CA (proxima `RootSource::CustomOnly`, reqwest `tls_certs_only`, `benches/http/reqwest_jobs.rs:332-335`), then one https GET with its own TCP and TLS handshake | 2.9355 ms | 1.2725 ms (range 1.0388-1.5272 ms, wider than ±15%) | 2.31 (lower is better; proxima is slower) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |
| `reqwest_jobs_tls_roots/redial_get/proxima` (`benches/http/reqwest_jobs.rs:376-378`) / `reqwest_jobs_tls_roots/redial_get/reqwest` (`benches/http/reqwest_jobs.rs:379-383`) | one https GET on an already built client; the bench asserts every request performs its own TCP and TLS connection (`benches/http/reqwest_jobs.rs:355-359`) | 1.7451 ms (range 1.4127-2.0796 ms, wider than ±15%) | 813.55 µs (range 608.73 µs-1.0576 ms, wider than ±15%) | 2.15 (lower is better; proxima is slower) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |

Proxima is about twice as slow as reqwest on both TLS rows (run of 2026-12-04, i7-9700K 8 cores, Linux 7.3.5-zen1, commit 75a16b1baea), and the ranges do not overlap on the fresh-client row (proxima 2.6022 ms and up, reqwest 1.5272 ms and below). On the redial row they do not overlap either (reqwest tops out at 1.0576 ms, proxima starts at 1.4127 ms). This bench does not say why; no profile was taken. Parity is asserted before timing (`benches/http/reqwest_jobs.rs:341-359`) and the header names the job neutral.

What proxima adds or lacks for these three jobs:

- Adds: JSON both ways on the universal `Client`, as `RequestBuilder::json` and `Response::json` (`src/client/request.rs:68`, `src/client/response.rs:51`), plus `Response::text`, `bytes`, `into_body` and `error_for_status` (`src/client/response.rs:46,35,42,60`).- Adds: client TLS settings are one config value that round-trips between a builder call and a config file (`src/client/handle.rs:1547-1576`).
- Cargo features: the h1 client is `http-prime-deps` (`./Cargo.toml:651`, in `default`); `tls_client` exists only under it (`src/client/handle.rs:640`); https upstreams on the hyper-backed path need `tls` (`./Cargo.toml:630`), and `http1-tls` (`proxima-http/Cargo.toml:136`) adds `hyper-rustls`. reqwest's equivalents are its `json` (`reqwest-0.13.5/Cargo.toml:143`) and `default-tls` (`reqwest-0.13.5/Cargo.toml:119`) features.
- Lacks: the bare `reqwest::get(url)` shape and any multi-host `Client`.
- Lacks: redirects, cookies and a blocking API; see the answer table below.
- Lacks: `.form(..)` bodies; `RequestBuilder` offers `header`, `query`, `body`, `json`, `text` and `send` (`src/client/request.rs:51,57,63,68,79,89`).

### Timeouts

reqwest: a total timeout on the builder or on one request, plus `read_timeout` and `connect_timeout` (`reqwest-0.13.5/src/async_impl/client.rs:1450,1462,1475`; per request `reqwest-0.13.5/src/async_impl/request.rs:294`). Its docs show these as signatures only, with no example block, so none is quoted.

proxima: `Client` has no `timeout()` method on purpose; its module doc says a timeout belongs in the spec (`src/client/mod.rs:4-6`). The spec key is `timeout`, a string such as `30s` or `500ms` (`proxima-http/src/http1/http_config.rs:94-97`), forwarded from the `http` shorthand to the upstream (`src/load.rs:709`). The one compiled example sets it a level down, on the h1 client's config:

```rust
let config = HttpUpstreamConfig {
    timeout: Some(std::time::Duration::from_millis(50)),
    ..HttpUpstreamConfig::default()
};
let client = H1ClientUpstream::new(upstream, "example.com", "test").with_config(config);
```

Source: `config` (`proxima-http/src/http1/client.rs:1494-1498`). The test asserts the call returns `ProximaError::Timeout` against a server that never answers (`proxima-http/src/http1/client.rs:1504-1508`). Run: `cargo test -p proxima-http --lib timeout_against_silent_server_returns_timeout_error`.

Gap, a timeout through the universal `Client`: no example or test builds `Client` with a `timeout` spec key and asserts the error. Missing example: `Client::from_value` with `"timeout"` against a silent origin, asserting `ProximaError::Timeout`. A caller can also drop the `send()` future, which closes the connection (`src/client/handle.rs:1278-1279`).

Microbench: the limit dominates the time, so the comparison is the overshoot past the limit (criterion mean minus the limit; a derived number).

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `reqwest_jobs_timeout/10ms/proxima_H1ClientUpstream` (`benches/http/reqwest_jobs.rs:523`, closure `:402`) / `reqwest_jobs_timeout/10ms/reqwest_timeout` (`benches/http/reqwest_jobs.rs:525`, closure `:431`) | one request to a server that never answers, send to the timeout error, 10 ms limit | 10.239 ms (overshoot 0.239 ms) | 11.175 ms (overshoot 1.175 ms) | time 0.916; overshoot 0.203 (lower is better) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |
| `reqwest_jobs_timeout/10ms/proxima_Client_spec_timeout` (`benches/http/reqwest_jobs.rs:524`, closure `:419`; universal `Client` with the `timeout` spec key, includes the worker hop) / `reqwest_jobs_timeout/10ms/reqwest_timeout` (`benches/http/reqwest_jobs.rs:525`) | the same request and limit | 10.333 ms (overshoot 0.333 ms) | 11.175 ms (overshoot 1.175 ms) | time 0.925; overshoot 0.283 (lower is better) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |
| `reqwest_jobs_timeout/50ms/proxima_H1ClientUpstream` (`benches/http/reqwest_jobs.rs:523`) / `reqwest_jobs_timeout/50ms/reqwest_timeout` (`benches/http/reqwest_jobs.rs:525`) | the same request, 50 ms limit | 50.243 ms (overshoot 0.243 ms) | 51.074 ms (overshoot 1.074 ms) | time 0.984; overshoot 0.226 (lower is better) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |
| `reqwest_jobs_timeout/50ms/proxima_Client_spec_timeout` (`benches/http/reqwest_jobs.rs:524`) / `reqwest_jobs_timeout/50ms/reqwest_timeout` (`benches/http/reqwest_jobs.rs:525`) | the same request, 50 ms limit | 50.339 ms (overshoot 0.339 ms) | 51.074 ms (overshoot 1.074 ms) | time 0.986; overshoot 0.316 (lower is better) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |

Every range is inside ±15% of its middle value (run of 2026-12-04, i7-9700K 8 cores, Linux 7.3.5-zen1, commit 75a16b1baea). Both proxima arms stay within about a third of a millisecond of the limit; reqwest overshoots by about one millisecond at both limits. The overshoot is the mean from criterion, not the bench's stderr `timeout_overshoot` lines (`benches/http/reqwest_jobs.rs:446`), which were not kept. The `Client` arm is slower than the h1 arm by about 0.09 ms at both limits; the bench header names the worker hop as part of that arm (`benches/http/reqwest_jobs.rs:11-16`), and no profile was taken.

What proxima adds or lacks for this job:

- Lacks: separate `connect_timeout` and `read_timeout`. There is one per-request `timeout` that bounds connect, request and response head, not the body (`proxima-http/src/http1/client.rs:990-997`, `:1004-1008`).
- Adds: a timeout is a spec value, so it is set from a config file or env with no recompile (`proxima-http/src/http1/http_config.rs:94-97`).

## Answer table

Every "absent" grep ran case-insensitive over `<scope>` = `proxima-http/src/http1/client.rs`,
`proxima-http/src/http1/client/`, `proxima-http/src/http2/client.rs`,
`proxima-http/src/http1/{upstream,prime_upstream,http_config}.rs`,
`proxima-http/src/http3/upstream.rs`, `proxima-http/src/websocket/`.

| question | proxima | reqwest 0.13.5 |
|---|---|---|
| is proxima faster than reqwest | not measured: the bench has a reqwest arm, `reqwest_Client` (`proxima-http/benches/bench_h1_client_compare.rs:263`), beside the hyper-util arm (`:220`); both are `rerun pending` (see Measured). reqwest runs over hyper-util (`reqwest-0.13.5/src/async_impl/client.rs:942`, `:2490`) | reqwest 0.13.5 |
| which one gives me redirects, cookies, proxies, blocking, JSON helpers | reqwest for redirects, cookies and blocking: proxima's clients have none of the three (rows below). proxima has JSON helpers and an HTTP CONNECT proxy on the universal `Client` (rows below) | reqwest has all five (rows below) |
| client types | `H1ClientUpstream<U: StreamUpstream>` (`proxima-http/src/http1/client.rs:218`), `H2ClientUpstream<U>` (`proxima-http/src/http2/client.rs:119`), `Http3Upstream` (`proxima-http/src/http3/upstream.rs:32`), `WebSocketUpstream` (`proxima-http/src/websocket/upstream.rs:35`), hyper-backed `HttpUpstream` (`proxima-http/src/http1/upstream.rs:22`) | one `Client` (`reqwest-0.13.5/src/async_impl/client.rs:93`) over `hyper_util::client::legacy::Client` (`:942`, `:2490`) |
| call shape | `SendPipe::call(Request<Bytes>) -> Result<Response<Bytes>, ProximaError>` (`proxima-http/src/http1/client.rs:980-985`) | `Client::get(url)...send().await`, builder per request (`reqwest-0.13.5/src/async_impl/request.rs`) |
| connection pooling | h1: lock-free `ArrayQueue` idle queue, one connection per in-flight call (`proxima-http/src/http1/client.rs:200-204`, `:218-227`), a closing reply is not pooled (`proxima-http/src/http1/client.rs:878`); hyper `HttpUpstream`: hyper-util pool tuned by `PoolConfig` (`shared_http.rs:25-56`); h3: one persistent QUIC connection (`http3/upstream.rs:30-31`); ws: one connection, no pool (`websocket/upstream.rs:33-34`); h2 client has no pool field (`http2/client.rs:119-124`) | hyper-util pool; `pool_idle_timeout`, `pool_max_idle_per_host` (`reqwest-0.13.5/src/async_impl/client.rs:88-89`, `:174-175`) |
| redirects | absent: `grep -niE 'redirect' <scope>` finds nothing; a 3xx is returned as `Ok` (`proxima-http/src/http1/client.rs:965-966`) | default policy, 10 hops, loop detection (`reqwest-0.13.5/src/redirect.rs:3-5`, `:21-22`); `ClientBuilder::redirect` (`reqwest-0.13.5/src/async_impl/client.rs:1392`) |
| cookies | absent: `grep -niE 'cookie' <scope>` finds nothing | `cookies` feature (`reqwest-0.13.5/Cargo.toml:109`), `cookie_store` (`reqwest-0.13.5/src/async_impl/client.rs:1195`) |
| TLS backend | caller supplies the transport; `proxima_tls` wrapper (`proxima-http/src/http1/client.rs:207-209`); hyper `HttpUpstream` uses `hyper-rustls` under `http1-tls` (`proxima-http/Cargo.toml:136`, `shared_http.rs:59`); h3 uses rustls, webpki-roots, ALPN `h3` (`http3/upstream.rs:94-101`) | `default-tls = ["rustls"]` (`reqwest-0.13.5/Cargo.toml:119`); `native-tls` selectable (`:151`) |
| HTTP/2 | native `H2ClientUpstream`, positional config only, no file or env source (`http2/client.rs:114-118`); hyper pool carries h2 knobs (`shared_http.rs:25-56`) | default feature set (`reqwest-0.13.5/Cargo.toml:113-118`), with `http2` (`:130`); `http2_prior_knowledge` (`reqwest-0.13.5/src/async_impl/client.rs:1580`) |
| HTTP/3 | `Http3Upstream` on quinn (`http3/upstream.rs:32`); feature `h3-upstream` (`./Cargo.toml:848`) | `http3` feature, `h3` + `h3-quinn` (`reqwest-0.13.5/Cargo.toml:136-142`); `http3_prior_knowledge` (`reqwest-0.13.5/src/async_impl/client.rs:1588`) |
| proxies | partial: `ClientBuilder::proxy(url)` writes the `proxy` spec key (`proxy` in `src/client/transport.rs:71`, `:87`), an HTTP CONNECT tunnel dialed before the upstream (`src/client/transport.rs:58-59`, `ConnectTunneledUpstream` in `proxima-http/src/http1/prime_upstream.rs:186`). No SOCKS and no env-var proxy: `grep -niE 'socks\|http_proxy\|https_proxy\|all_proxy' <scope>` finds nothing | `Proxy::http`, `Proxy::all`, socks4/5 schemes (`reqwest-0.13.5/src/proxy.rs:30-51`, `:130`); `NO_PROXY` (`:477`); `system-proxy` is a default feature (`reqwest-0.13.5/Cargo.toml:117`) |
| retries | h1 client replays once on a stale reused idempotent connection (`proxima-http/src/http1/client.rs:1048-1053`); general retry is the separate `Retry` pipe with a budget (`proxima-primitives/src/pipe/retry.rs:135-144`), attached by the `"retry"` spec key (`src/load.rs:1083-1086`) | `ClientBuilder::retry`, budgeted `retry::Builder` over `tower::retry::Retry` (`reqwest-0.13.5/src/async_impl/client.rs:1411`, `:1031`; `reqwest-0.13.5/src/retry.rs:1-12`) |
| timeouts | per-request `timeout` in `HttpUpstreamConfig` (`proxima-http/src/http1/http_config.rs:50-52`), bounds connect + request + response head, not the body (`proxima-http/src/http1/client.rs:990-997`, `:1004-1008`); error is `ProximaError::Timeout` | `timeout` (`reqwest-0.13.5/src/async_impl/client.rs:1450`), `read_timeout` (`:1462`), `connect_timeout` (`:1475`); per request (`reqwest-0.13.5/src/async_impl/request.rs:294`) |
| blocking API | absent: `grep -niE 'blocking' <scope>` matches only a sync `Mutex` import (`websocket/mod.rs:21`) | `blocking` feature (`reqwest-0.13.5/Cargo.toml:96`, `reqwest-0.13.5/src/lib.rs:373-374`) |
| wasm | not verified: `grep -n wasm proxima-http/Cargo.toml` finds nothing, workspace has `examples/wasm` (`./Cargo.toml:9`), no wasm32 build of the clients was run | fetch-based client on `wasm32` (`reqwest-0.13.5/src/lib.rs:180-181`, `reqwest-0.13.5/src/wasm/`) |
| body streaming | response body `Collect` (default) or `Drain` (`http1/response_config.rs:17,20,25-29`); a streamed body returns its connection to the pool when drained (`proxima-http/src/http1/client.rs:720-722`) | `Response::bytes_stream` (`reqwest-0.13.5/src/async_impl/response.rs:351`) |
| JSON helpers | present on the universal `Client`: `RequestBuilder::json` (`json` in `src/client/request.rs:68`) and `Response::json` (`json` in `src/client/response.rs:51`). Absent on the transport clients in `<scope>` and on `Request`: `grep -n 'fn json' proxima-primitives/src/pipe/request.rs` finds nothing | `RequestBuilder::json` (`reqwest-0.13.5/src/async_impl/request.rs:466`), `Response::json` (`reqwest-0.13.5/src/async_impl/response.rs:269`), feature `json` (`reqwest-0.13.5/Cargo.toml:143`) |
| websocket | `WebSocketUpstream`, feature `websocket-upstream` (`./Cargo.toml:793`) | not on `Client`; `reqwest-0.13.5/src/async_impl/upgrade.rs` exposes an upgraded stream only |
| config source | `H1ClientConfig` from TOML or env via `from_config` (`proxima-http/src/http1/client.rs:406`); upstreams from JSON specs (`src/load.rs:594-620`) | Rust builder only |

## Upstream pipes the root crate registers

| spec | builds | where |
|---|---|---|
| `"http"` | prime-native h1 client by default; hyper-backed only when prime is unavailable | `src/load.rs:344-351` |
| `"http-tokio"` | hyper-backed factory, chosen per upstream with `"wire":"tokio"` | `src/load.rs:364-372,619` |
| `{"http": url, "transport": "quic"}` | canonicalised to the h3 upstream | `src/load.rs:724,1332` |

## Measured

No number on this page comes from an old run. The h1 client bench has a reqwest arm
(`reqwest_Client`, `proxima-http/benches/bench_h1_client_compare.rs:263`), so the second row compares proxima to reqwest. The other rows are the nearest
arms to reqwest: their incumbent is named in the first column
and is not reqwest. Every cell is filled from the linux run except the websocket row, which is `rerun pending` (bench_ws_upstream rerun running).
Ratio is proxima over incumbent. Lower is better in every
row (time per call). Each arm cite is the `file:line` of the proxima arm and
the incumbent arm. `bench_h1_client_compare` states its own scope in
`proxima-http/benches/bench_h1_client_compare.rs:8-42`: the prime client's
value is dropping hyper and tokio from the dependency closure, not raw
throughput (`:41-42`).

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| h1 client GET: `composition:collect_all/prime_H1ClientUpstream` / hyper-util `design-favors:incumbent/hyper_SharedHttpClient` (`proxima-http/benches/bench_h1_client_compare.rs:296` / `:220`) | 64b 8.739 µs; 8192b 10.72 µs; 65536b 24.84 µs | 64b 11.86 µs; 8192b 13.86 µs; 65536b 22.59 µs | 64b 0.74; 8192b 0.77; 65536b 1.10 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h1 client GET: `composition:collect_all/prime_H1ClientUpstream` (`proxima-http/benches/bench_h1_client_compare.rs:296`) / `design-favors:incumbent/reqwest_Client` (`:263`), reqwest over hyper-util with `http1_only()` and `no_proxy()` (`:258`) | 64b 8.739 µs; 8192b 10.72 µs; 65536b 24.84 µs | 64b 17.74 µs; 8192b 19.43 µs; 65536b 28.59 µs | 64b 0.49; 8192b 0.55; 65536b 0.87 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h1 client GET, drained body: `composition:drain_framing/prime_H1ClientUpstream` / hyper-util `SharedHttpClient`; lines `proxima-http/benches/bench_h1_client_compare.rs:331` / `:220` | 64b 7.966 µs; 8192b 9.204 µs; 65536b 18.67 µs | 64b 11.86 µs; 8192b 13.86 µs; 65536b 22.59 µs | 64b 0.67; 8192b 0.66; 65536b 0.83 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h1 codec only, bodies 64 B, 8 KB, 64 KB: `encode+parse+decode` / no incumbent arm (`proxima-http/benches/bench_h1_client_compare.rs:126`) | 64b 134 ns; 8192b 136 ns; 65536b 138 ns | no arm | n/a | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h1 codec adversarial: `partial_head`, `malformed_status_line`, `bad_http_version` / no incumbent arm (`proxima-http/benches/bench_h1_client_compare.rs:169,180,191`) | partial_head 67.6 ns; malformed_status_line 62.9 ns; bad_http_version 62.8 ns | no arm | n/a | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| websocket send/recv, warm connection: `ws_upstream_proxima` / async-tungstenite (`benches/bench_ws_upstream.rs:87` / `:117`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h3 upstream call: `h3_upstream_proxima` / `h3` + `h3-quinn` parity arm (`benches/bench_h3_upstream.rs:230` / `:303`) | 43.2 µs | 44.16 µs | 0.98 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |

reqwest's own h3 path is `h3` + `h3-quinn` (`reqwest-0.13.5/Cargo.toml:136-142`),
so the h3 parity arm is a proxy for reqwest's transport, not a reqwest run.

## Run it

| target | command | required-features |
|---|---|---|
| `bench_h1_client_compare` | `cargo bench -p proxima-http --bench bench_h1_client_compare --features http1,http1-stream-client` | `proxima-http/Cargo.toml:266` |
| `bench_ws_upstream` | `cargo bench --bench bench_ws_upstream --features websocket-upstream,tokio` | `./Cargo.toml:1189` |
| `bench_h3_upstream` | `cargo bench --bench bench_h3_upstream --features h3-upstream` | `./Cargo.toml:1201` |

## Gaps

| missing | closes it |
|---|---|
| reqwest arm covers h1 plain-text GET only | add reqwest arms for the other protocols. Today the arm is `reqwest_Client` with `http1_only()` and `no_proxy()` and no TLS feature (`proxima-http/benches/bench_h1_client_compare.rs:255-261`, `:36-37`); h2, h3, websocket, redirects and concurrency have no reqwest arm |
| h3 and h2 client vs reqwest | a `reqwest` arm in `benches/bench_h3_upstream.rs` using `http3_prior_knowledge` (reqwest `reqwest-0.13.5/src/async_impl/client.rs:1588`); no bench exists for `H2ClientUpstream`, one would be new |
| pool behaviour under concurrency | no bench of idle-queue size against `pool_max_idle_per_host`; add N concurrent calls to the client bench |

## Where the designs differ

| axis | proxima | reqwest |
|---|---|---|
| shape | the client is one transform pipe, `Request<Bytes>` to `Response<Bytes>` (`proxima-http/src/http1/client.rs:15-24`) | builder-driven `Client`, `Request`, `Response` |
| transport | any `StreamUpstream`; the client never names a socket type (`proxima-http/src/http1/client.rs:205-210`) | hyper-util connector, TLS chosen by feature (`reqwest-0.13.5/src/connect.rs`) |
| policy | retry, rate limit, transform are separate pipes stacked by `apply_middleware_stack` (`src/load.rs:1078-1100`) | policy inside the `Client`, composed on tower layers (`reqwest-0.13.5/src/async_impl/client.rs:61-62`) |
| status handling | 404 and 503 return `Ok`; a verdict is a composed pipe (`proxima-http/src/http1/client.rs:965-968`) | `error_for_status` is opt-in (`reqwest-0.13.5/src/async_impl/response.rs:378`) |
| runtime | prime default, tokio opt-in (`./Cargo.toml:533-545`) | tokio (`TokioExecutor`, reqwest `reqwest-0.13.5/src/async_impl/client.rs:942`) |
