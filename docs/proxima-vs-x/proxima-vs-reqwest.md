# proxima vs reqwest

Counterpart: proxima's outbound HTTP side, the h1, h2 and h3 clients in
proxima-http (each a `SendPipe`: request in, response out), plus the upstream
pipes the root crate registers. Incumbent: reqwest 0.13.5, read from
`<cargo registry src>/index.crates.io-1949cf8c6b5b557f/reqwest-0.13.5/`. reqwest
is a dev-dependency of proxima-http only, for one bench arm (`proxima-http/Cargo.toml:97`; locked at 0.13.5, `./Cargo.lock:5896-5897`). No library code depends on it.

reqwest owns pooling, redirects, cookies, proxies, retries and decompression in
one `Client`. proxima ships transport clients and composes policy around them
as separate pipes, so several rows below read "built elsewhere" or absent.

## Answer table

Every "absent" grep ran case-insensitive over `<scope>` = `proxima-http/src/http1/client.rs`,
`proxima-http/src/http1/client/`, `proxima-http/src/http2/client.rs`,
`proxima-http/src/http1/{upstream,prime_upstream,http_config}.rs`,
`proxima-http/src/http3/upstream.rs`, `proxima-http/src/websocket/`.

| question | proxima | reqwest 0.13.5 |
|---|---|---|
| is proxima faster than reqwest | not measured: the bench has a reqwest arm, `reqwest_Client` (`proxima-http/benches/bench_h1_client_compare.rs:263`), beside the hyper-util arm (`:220`); both are `rerun pending` (see Measured). reqwest runs over hyper-util (`reqwest-0.13.5/src/async_impl/client.rs:942`, `:2490`) | reqwest 0.13.5 |
| which one gives me redirects, cookies, proxies, blocking, JSON helpers | reqwest. proxima's clients have none of the five (rows below) | reqwest has all five (rows below) |
| client types | `H1ClientUpstream<U: StreamUpstream>` (`proxima-http/src/http1/client.rs:218`), `H2ClientUpstream<U>` (`proxima-http/src/http2/client.rs:119`), `Http3Upstream` (`proxima-http/src/http3/upstream.rs:32`), `WebSocketUpstream` (`proxima-http/src/websocket/upstream.rs:35`), hyper-backed `HttpUpstream` (`proxima-http/src/http1/upstream.rs:22`) | one `Client` (`reqwest-0.13.5/src/async_impl/client.rs:93`) over `hyper_util::client::legacy::Client` (`:942`, `:2490`) |
| call shape | `SendPipe::call(Request<Bytes>) -> Result<Response<Bytes>, ProximaError>` (`proxima-http/src/http1/client.rs:978-983`) | `Client::get(url)...send().await`, builder per request (`reqwest-0.13.5/src/async_impl/request.rs`) |
| connection pooling | h1: lock-free `ArrayQueue` idle queue, one connection per in-flight call (`proxima-http/src/http1/client.rs:200-204`, `:218-227`), a closing reply is not pooled (`proxima-http/src/http1/client.rs:881`); hyper `HttpUpstream`: hyper-util pool tuned by `PoolConfig` (`shared_http.rs:25-56`); h3: one persistent QUIC connection (`http3/upstream.rs:30-31`); ws: one connection, no pool (`websocket/upstream.rs:33-34`); h2 client has no pool field (`http2/client.rs:119-124`) | hyper-util pool; `pool_idle_timeout`, `pool_max_idle_per_host` (`reqwest-0.13.5/src/async_impl/client.rs:88-89`, `:174-175`) |
| redirects | absent: `grep -niE 'redirect' <scope>` finds nothing; a 3xx is returned as `Ok` (`proxima-http/src/http1/client.rs:963-964`) | default policy, 10 hops, loop detection (`reqwest-0.13.5/src/redirect.rs:3-5`, `:21-22`); `ClientBuilder::redirect` (`reqwest-0.13.5/src/async_impl/client.rs:1392`) |
| cookies | absent: `grep -niE 'cookie' <scope>` finds nothing | `cookies` feature (`reqwest-0.13.5/Cargo.toml:109`), `cookie_store` (`reqwest-0.13.5/src/async_impl/client.rs:1195`) |
| TLS backend | caller supplies the transport; `proxima_tls` wrapper (`proxima-http/src/http1/client.rs:207-209`); hyper `HttpUpstream` uses `hyper-rustls` under `http1-tls` (`proxima-http/Cargo.toml:135`, `shared_http.rs:57-58`); h3 uses rustls, webpki-roots, ALPN `h3` (`http3/upstream.rs:94-101`) | `default-tls = ["rustls"]` (`reqwest-0.13.5/Cargo.toml:119`); `native-tls` selectable (`:151`) |
| HTTP/2 | native `H2ClientUpstream`, positional config only, no file or env source (`http2/client.rs:114-118`); hyper pool carries h2 knobs (`shared_http.rs:25-56`) | default feature set (`reqwest-0.13.5/Cargo.toml:113-118`), with `http2` (`:130`); `http2_prior_knowledge` (`reqwest-0.13.5/src/async_impl/client.rs:1580`) |
| HTTP/3 | `Http3Upstream` on quinn (`http3/upstream.rs:32`); feature `h3-upstream` (`./Cargo.toml:846`) | `http3` feature, `h3` + `h3-quinn` (`reqwest-0.13.5/Cargo.toml:136-142`); `http3_prior_knowledge` (`reqwest-0.13.5/src/async_impl/client.rs:1588`) |
| proxies | absent: `grep -niE 'socks\|http_proxy\|https_proxy\|all_proxy' <scope>` finds nothing | `Proxy::http`, `Proxy::all`, socks4/5 schemes (`reqwest-0.13.5/src/proxy.rs:30-51`, `:130`); `NO_PROXY` (`:477`); `system-proxy` is a default feature (`reqwest-0.13.5/Cargo.toml:117`) |
| retries | h1 client replays once on a stale reused idempotent connection (`proxima-http/src/http1/client.rs:1046-1051`); general retry is the separate `Retry` pipe with a budget (`proxima-primitives/src/pipe/retry.rs:135-144`), attached by the `"retry"` spec key (`src/load.rs:1083-1086`) | `ClientBuilder::retry`, budgeted `retry::Builder` over `tower::retry::Retry` (`reqwest-0.13.5/src/async_impl/client.rs:1411`, `:1031`; `reqwest-0.13.5/src/retry.rs:1-12`) |
| timeouts | per-request `timeout` in `HttpUpstreamConfig` (`proxima-http/src/http1/http_config.rs:50-52`), bounds connect + request + response head, not the body (`proxima-http/src/http1/client.rs:988-995`, `:1002-1006`); error is `ProximaError::Timeout` | `timeout` (`reqwest-0.13.5/src/async_impl/client.rs:1450`), `read_timeout` (`:1462`), `connect_timeout` (`:1475`); per request (`reqwest-0.13.5/src/async_impl/request.rs:294`) |
| blocking API | absent: `grep -niE 'blocking' <scope>` matches only a sync `Mutex` import (`websocket/mod.rs:21`) | `blocking` feature (`reqwest-0.13.5/Cargo.toml:96`, `reqwest-0.13.5/src/lib.rs:373-374`) |
| wasm | not verified: `grep -n wasm proxima-http/Cargo.toml` finds nothing, workspace has `examples/wasm` (`./Cargo.toml:9`), no wasm32 build of the clients was run | fetch-based client on `wasm32` (`reqwest-0.13.5/src/lib.rs:180-181`, `reqwest-0.13.5/src/wasm/`) |
| body streaming | response body `Collect` (default) or `Drain` (`http1/response_config.rs:17,20,25-29`); a streamed body returns its connection to the pool when drained (`proxima-http/src/http1/client.rs:723-725`) | `Response::bytes_stream` (`reqwest-0.13.5/src/async_impl/response.rs:351`) |
| JSON helpers | absent: `grep -n 'fn json' proxima-primitives/src/pipe/request.rs` finds nothing; `serde_json` appears only to build a client from a spec (`prime_upstream.rs:76`, `proxima-http/src/http1/upstream.rs:309`) | `RequestBuilder::json` (`reqwest-0.13.5/src/async_impl/request.rs:466`), `Response::json` (`reqwest-0.13.5/src/async_impl/response.rs:269`), feature `json` (`reqwest-0.13.5/Cargo.toml:143`) |
| websocket | `WebSocketUpstream`, feature `websocket-upstream` (`./Cargo.toml:791`) | not on `Client`; `reqwest-0.13.5/src/async_impl/upgrade.rs` exposes an upgraded stream only |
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
and is not reqwest. Every cell is `rerun pending` until the commands under Run it are run
at a known commit. Ratio is proxima over incumbent. Lower is better in every
row (time per call). Each arm cite is the `file:line` of the proxima arm and
the incumbent arm. `bench_h1_client_compare` states its own scope in
`proxima-http/benches/bench_h1_client_compare.rs:8-42`: the prime client's
value is dropping hyper and tokio from the dependency closure, not raw
throughput (`:41-42`).

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| h1 client GET: `composition:collect_all/prime_H1ClientUpstream` / hyper-util `design-favors:incumbent/hyper_SharedHttpClient` (`proxima-http/benches/bench_h1_client_compare.rs:296` / `:220`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h1 client GET: `composition:collect_all/prime_H1ClientUpstream` (`proxima-http/benches/bench_h1_client_compare.rs:296`) / `design-favors:incumbent/reqwest_Client` (`:263`), reqwest over hyper-util with `http1_only()` and `no_proxy()` (`:258`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h1 client GET, drained body: `composition:drain_framing/prime_H1ClientUpstream` / hyper-util `SharedHttpClient`; lines `proxima-http/benches/bench_h1_client_compare.rs:331` / `:220` | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h1 codec only, bodies 64 B, 8 KB, 64 KB: `encode+parse+decode` / no incumbent arm (`proxima-http/benches/bench_h1_client_compare.rs:126`) | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h1 codec adversarial: `partial_head`, `malformed_status_line`, `bad_http_version` / no incumbent arm (`proxima-http/benches/bench_h1_client_compare.rs:169,180,191`) | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| websocket send/recv, warm connection: `ws_upstream_proxima` / async-tungstenite (`benches/bench_ws_upstream.rs:87` / `:117`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h3 upstream call: `h3_upstream_proxima` / `h3` + `h3-quinn` parity arm (`benches/bench_h3_upstream.rs:230` / `:303`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |

reqwest's own h3 path is `h3` + `h3-quinn` (`reqwest-0.13.5/Cargo.toml:136-142`),
so the h3 parity arm is a proxy for reqwest's transport, not a reqwest run.

## Run it

| target | command | required-features |
|---|---|---|
| `bench_h1_client_compare` | `cargo bench -p proxima-http --bench bench_h1_client_compare --features http1,http1-stream-client` | `proxima-http/Cargo.toml:266` |
| `bench_ws_upstream` | `cargo bench --bench bench_ws_upstream --features websocket-upstream` | `./Cargo.toml:1188` |
| `bench_h3_upstream` | `cargo bench --bench bench_h3_upstream --features h3-upstream` | `./Cargo.toml:1195` |

## Gaps

| missing | closes it |
|---|---|
| reqwest arm covers h1 plain-text GET only | add reqwest arms for the other protocols. Today the arm is `reqwest_Client` with `http1_only()` and `no_proxy()` and no TLS feature (`proxima-http/benches/bench_h1_client_compare.rs:255-261`, `:36-37`); h2, h3, websocket, redirects and concurrency have no reqwest arm |
| h3 and h2 client vs reqwest | a `reqwest` arm in `benches/bench_h3_upstream.rs` using `http3_prior_knowledge` (reqwest `reqwest-0.13.5/src/async_impl/client.rs:1588`); no bench exists for `H2ClientUpstream`, one would be new |
| pool behaviour under concurrency | no bench of idle-queue size against `pool_max_idle_per_host`; add N concurrent calls to the client bench |

## Where the designs differ

| axis | proxima | reqwest |
|---|---|---|
| shape | the client is one transform pipe, `Request<Bytes>` to `Response<Bytes>` (`proxima-http/src/http1/client.rs:12-24`) | builder-driven `Client`, `Request`, `Response` |
| transport | any `StreamUpstream`; the client never names a socket type (`proxima-http/src/http1/client.rs:205-210`) | hyper-util connector, TLS chosen by feature (`reqwest-0.13.5/src/connect.rs`) |
| policy | retry, rate limit, transform are separate pipes stacked by `apply_middleware_stack` (`src/load.rs:1078-1100`) | policy inside the `Client`, composed on tower layers (`reqwest-0.13.5/src/async_impl/client.rs:61-62`) |
| status handling | 404 and 503 return `Ok`; a verdict is a composed pipe (`proxima-http/src/http1/client.rs:963-966`) | `error_for_status` is opt-in (`reqwest-0.13.5/src/async_impl/response.rs:378`) |
| runtime | prime default, tokio opt-in (`./Cargo.toml:531-541`) | tokio (`TokioExecutor`, reqwest `reqwest-0.13.5/src/async_impl/client.rs:942`) |
