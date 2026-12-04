# proxima vs hyper

Counterpart: proxima-http's native h1 and h2 server and client, built on the
sans-IO codecs in proxima-protocols. Incumbent: hyper 1.11.0 (`./Cargo.lock:2318-2319`),
read from `<cargo registry src>/index.crates.io-1949cf8c6b5b557f/hyper-1.11.0/`.

Status: the Measured table below is filled from the linux run of commit 930bb0fcb18 (i7-9700K 8 cores, Linux 7.3.5-zen1, 2026-12-03 to 2026-12-04). A cell reads `not a latency` where the criterion estimate is a percentile divided by the iteration count.

## Use it

Two jobs people use hyper for: serve HTTP/1 and HTTP/2 on one port, and make a client request. Each job shows hyper's idiomatic code, then proxima's, then what to know before swapping.

How to read the blocks. Proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation and `//!` doc-comment markers are stripped and `// ...` marks lines left out, nothing else is changed. No cargo ran for this page, so none of the commands below was run here; each is the command the file documents, or its `[[example]]` / `[[test]]` `required-features` entry.

hyper 1.11.0's published crate has no `examples/` directory. The runnable hyper examples are in its companion `hyper-util` 0.1.20 (`./Cargo.lock:2370-2371`), so those are the incumbent snippets, cited as `hyper-util-0.1.20/...`.

### Serve HTTP/1 and HTTP/2

hyper: you write the accept loop; hyper-util's auto `Builder` serves either an h1 or an h2 connection (`hyper-util-0.1.20/src/server/conn/auto/mod.rs:55`) and `service_fn` turns the handler into a `Service`.

```rust
async fn handle_request(
    _request: Request<Incoming>,
) -> Result<Response<BoxBody<Bytes, Infallible>>, Infallible> {
    let response = Response::builder()
        .header(CONTENT_TYPE, "text/plain")
        .body(Full::new(Bytes::from("Hello, world!\n")).boxed())
        .expect("values provided to the builder should be valid");

    Ok(response)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn Error + Send + Sync + 'static>> {
    let listen_addr = "127.0.0.1:8000";
    let tcp_listener = TcpListener::bind(listen_addr).await?;
    // ...
    loop {
        let (stream, addr) = match tcp_listener.accept().await {
            // ...
        };

        let serve_connection = async move {
            // ...
            let result = Builder::new(TokioExecutor::new())
                .serve_connection(TokioIo::new(stream), service_fn(handle_request))
                .await;
            // ...
        };

        join_set.spawn(serve_connection);
    }

    // ...
}
```

Source: `handle_request` (`hyper-util-0.1.20/examples/server.rs:26-35`), `main` (`hyper-util-0.1.20/examples/server.rs:37-75`). Run, inside `hyper-util`: `cargo run --example server --features full` (its `required-features` are `server`, `http1`, `tokio`, `hyper-util-0.1.20/Cargo.toml:128-135`; `full` is a superset, `hyper-util-0.1.20/Cargo.toml:80`).

proxima, app form: a handler is a bare `async fn`, `App::mount` registers it, `app.serve` binds and returns once accepting. `RunConfig::http` names the h1+h2 listener; there is no accept loop to write.

```rust
#[proxima::instrument]
async fn hello(_request: Request<Bytes>) -> Result<Response<Bytes>, ProximaError> {
    Ok(Response::ok("hello, proxima\n"))
}

#[proxima::main]
async fn main() -> Result<(), ProximaError> {
    let bind = SocketAddr::from((Ipv4Addr::LOCALHOST, 8080));

    let app = App::new()?;
    app.mount("/", hello)?;

    // ...
    let server = app.serve(RunConfig::http(bind)).await?;
    println!("listening on http://{bind}");

    // ...
    server.run_until_signal().await;
    Ok(())
}
```

Source: `hello` (`examples/hello/main.rs:39-60`). Run: `cargo run --example hello --features http1-native` (the file's own doc, `examples/hello/main.rs:6`; `required-features` at `./Cargo.toml:1686`). The feature is required because without it `App::serve(RunConfig::http(..))` fails at run time with `Registry("no listen protocol named 'http'")`, not at compile time (`./Cargo.toml:1683-1685`).

proxima, listener form: `Listener::builder()` is the second front door onto the same serve path. `.any()` binds one port and classifies each connection by its leading bytes, so an h1 client and an h2 prior-knowledge client both reach the same handler. `.accept("h2")` narrows a port to one wire.

```rust
let any_server = Listener::builder()
    .bind(any_bind)
    .any()
    .handle(into_handle(ConstantOk))
    .serve()
    .await?;
// ...
let pinned_server = Listener::builder()
    .bind(pinned_bind)
    .accept("h2")
    .handle(into_handle(ConstantOk))
    .serve()
    .await?;
```

Source: `any_bind` (`examples/any_listener.rs:123-128`) and `pinned_bind` (`examples/any_listener.rs:149-154`); the handler `ConstantOk` is a `SendPipe` impl (`examples/any_listener.rs:45-58`). Run: `cargo run --example any_listener --features http1-native` (`examples/any_listener.rs:25`; `required-features` are `http1-native`, `http2`, `http-prime-deps`, `./Cargo.toml:1904`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima::Connection (duplex transport, async server task)` (`benches/http/h1_vs_hyper.rs:151`) / `hyper::server::conn::http1 (duplex transport)` (`benches/http/h1_vs_hyper.rs:76`) | one warm h1 GET over an in-process duplex pipe, fixed response, no socket | 1.333 µs (1.328 µs to 1.401 µs) | 2.015 µs (1.981 µs to 2.06 µs) | 0.66 (lower is better) | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median shown with min to max, 100 criterion samples each |
| `proxima::Connection streaming (duplex)` (`benches/http/h1_streaming.rs:274`) / `hyper::server::conn::http1 streaming (duplex)` (`benches/http/h1_streaming.rs:208`) | one h1 streamed response over a duplex pipe | 25.47 µs (21.16 µs to 30.28 µs) | 27.51 µs (19.45 µs to 39.99 µs) | 0.93 (lower is better) | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median shown with min to max, 100 criterion samples each |
| `proxima::Connection (loopback)` (`benches/http/h1_vs_pingora.rs:229`) / `hyper::server::conn::http1 (loopback)` (`benches/http/h1_vs_pingora.rs:236`) | one h1 GET over loopback TCP, fixed response | 50.78 µs (49.89 µs to 52.08 µs) | 55.23 µs (53.37 µs to 57.77 µs) | 0.92 (lower is better) | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median shown with min to max, 100 criterion samples each |
| `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) / `hyper` (`benches/http/h1_tail_vs_incumbents.rs:303`), concurrency 1, p50 | one minimal h1 GET over loopback TCP, keep-alive, client-observed latency | 7.05 us | 8.40 us | 0.84 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 398437 / 346543, 3 s window |
| `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) / `hyper` (`benches/http/h1_tail_vs_incumbents.rs:303`), concurrency 10, p50 | one minimal h1 GET over loopback TCP, keep-alive, client-observed latency | 35.33 us | 42.53 us | 0.83 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 841589 / 700898, 3 s window |
| `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) / `hyper` (`benches/http/h1_tail_vs_incumbents.rs:303`), concurrency 100, p50 | one minimal h1 GET over loopback TCP, keep-alive, client-observed latency | 351.49 us | 414.72 us | 0.85 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 838099 / 712834, 3 s window |
| `proxima::serve_h2_connection (warm)` (`benches/http/h2_vs_hyper.rs:178`) / `hyper::server::conn::http2 (warm)` (`benches/http/h2_vs_hyper.rs:187`) | one warm h2 GET on one stream, fixed response | 52.62 µs (31.03 µs to 57.35 µs) | 38.78 µs (28.29 µs to 58.32 µs) | 1.36 (lower is better) | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median shown with min to max, 100 criterion samples each |
| `proxima::serve_h2_connection (native, warm)` (`benches/http/h2_vs_pingora.rs:277`) / `hyper::http2::Builder (warm)` (`benches/http/h2_vs_pingora.rs:286`) | one warm h2 GET on one stream, fixed response | 39.7 µs (31.3 µs to 51.89 µs) | 35 µs (33.64 µs to 44.64 µs) | 1.13 (lower is better) | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median shown with min to max, 100 criterion samples each |
| `proxima_native` (`benches/http/h2_tail_vs_incumbents.rs:287`) / `hyper` (`benches/http/h2_tail_vs_incumbents.rs:288`), concurrency 1, p50 | one minimal h2 GET, warm client, client-observed latency | 12.00 us | 14.47 us | 0.83 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 244190 / 203801, 3 s window |
| `proxima_native` (`benches/http/h2_tail_vs_incumbents.rs:287`) / `hyper` (`benches/http/h2_tail_vs_incumbents.rs:288`), concurrency 10, p50 | one minimal h2 GET, warm client, client-observed latency | 56.29 us | 58.24 us | 0.97 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 522152 / 533806, 3 s window |
| `proxima_native` (`benches/http/h2_tail_vs_incumbents.rs:287`) / `hyper` (`benches/http/h2_tail_vs_incumbents.rs:288`), concurrency 100, p50 | one minimal h2 GET, warm client, client-observed latency | 459.01 us | 406.78 us | 1.13 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 657096 / 717032, 3 s window |
| `proxima_native_default_tokio/streams=1` (`benches/http/h2_tail_scaling.rs:338`) / `hyper_default_tokio/streams=1` (`benches/http/h2_tail_scaling.rs:356`) | 1 concurrent h2 streams on one connection, time per round | 32.55 µs | 39.37 µs | 0.83 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `proxima_native_default_tokio/streams=10` (`benches/http/h2_tail_scaling.rs:338`) / `hyper_default_tokio/streams=10` (`benches/http/h2_tail_scaling.rs:356`) | 10 concurrent h2 streams on one connection, time per round | 82.09 µs | 104 µs | 0.79 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `proxima_native_default_tokio/streams=100` (`benches/http/h2_tail_scaling.rs:338`) / `hyper_default_tokio/streams=100` (`benches/http/h2_tail_scaling.rs:356`) | 100 concurrent h2 streams on one connection, time per round | 533.2 µs | 626.4 µs | 0.85 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `proxima_on_prime` (`benches/h2_runtime_swap.rs:498`) / `tokio_hyper` (`benches/h2_runtime_swap.rs:464`); proxima runs on the prime runtime, hyper on tokio | one h2 request in the 5-way load group | 33.23 µs | 35.41 µs | 0.94 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `proxima_native_per_core` (`benches/h2_runtime_swap.rs:410`) / `hyper_default_tokio` (`benches/h2_runtime_swap.rs:419`); proxima per-core runtime, hyper default tokio | one h2 request, per-core against work-stealing runtime | 27.02 µs | 39.96 µs | 0.68 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |

Every arm serves a fixed response; none runs the job's `.any()` port sniff, the `App` mount or shutdown. The `h2_tail_multi_conn` criterion estimates are left out: the bench returns one percentile from `iter_custom` (`benches/http/h2_tail_multi_conn.rs:386-395`) and criterion divides it by the iteration count, so the estimate is not a latency.

What proxima adds or lacks for this job:

- Adds: one handler type serves both wires, and the wire is chosen by the builder, not by code in the handler. `.any()` sniffs, `.accept("h2")` pins, and the app form's `RunConfig::http` is the fixed h1+h2 pair. An h1 client dialing an h2-pinned port gets no HTTP response at all, not an error status (`examples/any_listener.rs:160-168`).
- Adds: graceful shutdown is one call, `server.run_until_signal()` (`examples/hello/main.rs:58`). hyper's version is a separate example, `hyper-util-0.1.20/examples/server_graceful.rs`, that you wire yourself.
- Cargo features: `http1-native` (`./Cargo.toml:618`) is the tokio-free h1 driver; `http2` (`./Cargo.toml:620`) maps to `http2-native` (`proxima-http/Cargo.toml:168`). Both are the in-tree codecs, not the `h2` crate. The `http1` feature (`./Cargo.toml:619`) adds the hyper/tokio stack back on top.
- Lacks: a hyper `Service` or a tower layer is not a proxima handler. `grep -rniE 'tower::Service|tower_service|hyper::service'` over `src`, `proxima-http/src`, `proxima-listen/src` and `proxima-primitives/src` finds nothing, so existing `service_fn` handlers are rewritten as `async fn(Request<Bytes>) -> Result<Response<Bytes>, ProximaError>` or as a `SendPipe`.
- Lacks: hyper's per-connection h1 builder knobs (`keep_alive`, `title_case_headers`, `max_buf_size`; `Builder` in `hyper-1.11.0/src/server/conn/http1.rs:55-67`). `grep -rniE 'title_case' proxima-http/src src proxima-listen/src` finds nothing, and `http1_max_buf_size` appears only on the hyper-backed client config (`proxima-http/src/http1/shared_http.rs:53`). The native h2 server announces fixed settings (`proxima-http/src/http2/server.rs:76-82`, see the table below).

### Make a client request

hyper: `Client::builder(..).build(HttpConnector::new())` from hyper-util's legacy client, then a `Request` with an explicit body type. The example refuses `https` URLs because TLS needs a connector you pick yourself (`hyper-util-0.1.20/examples/client.rs:17-23`).

```rust
let client = Client::builder(hyper_util::rt::TokioExecutor::new()).build(HttpConnector::new());

let req = Request::builder()
    .uri(url)
    .body(Empty::<bytes::Bytes>::new())?;

let resp = client.request(req).await?;
```

Source: `client` (`hyper-util-0.1.20/examples/client.rs:25-31`). Run, inside `hyper-util`: `cargo run --example client --features full -- http://127.0.0.1:8000/` (`required-features` `client-legacy`, `http1`, `tokio`, `hyper-util-0.1.20/Cargo.toml:119-126`).

proxima: the universal `Client` is bound to a base URL; each request names a method and a path. `Client::http` defaults to the prime h1 backend (`src/client/handle.rs:141-144`).

```rust
let client = Client::builder()
    .http(format!("http://{bind_1}"))
    .tcp()
    .build()?;
let response = client.call("GET", "/").send().await?;
assert_eq!(response.status(), 200);
```

Source: `client` (`examples/sugar_composition.rs:75-80`). Run: `cargo run --example sugar_composition --features "http1-native,tls,http3,kafka-listener,dns-listener"` (`examples/sugar_composition.rs:21`; `./Cargo.toml:1941`). The one-liner, `Client::http(url)`, dials the same backend:

```rust
let client = Client::http(format!("http://127.0.0.1:{port}")).expect("build client");
```

Source: `client` (`tests/ptu_both_wires.rs:76`). Run: `cargo test --test ptu_both_wires --features "http-hyper,tokio-runtime,runtime-tokio" default_upstream_stays_on_the_prime_wire` (`tests/ptu_both_wires.rs:11`). For HTTPS the client asserts TLS on the URL:

```rust
Client::builder()
    .https(format!("https://{bind_2}"))
    .tls()
    .build()?;
```

Source: `bind_2` (`examples/sugar_composition.rs:114-117`), same command as above. That file builds this client but never sends through it (`examples/sugar_composition.rs:106-113`); a send with custom trust roots is on the proxima-vs-reqwest page.

The h2 client is a separate, positional type, `H2ClientUpstream`, not a `Client` axis:

```rust
let client =
    H2ClientUpstream::new(PrimeTcpUpstream::new(addr), format!("{addr}"), false, label);
```

Source: `client` (`examples/any_listener.rs:87-88`), run with `any_listener` above.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `composition:collect_all/prime_H1ClientUpstream/64b` (`proxima-http/benches/bench_h1_client_compare.rs:296`) / `design-favors:incumbent/hyper_SharedHttpClient/64b` (`proxima-http/benches/bench_h1_client_compare.rs:220`) | one h1 GET over loopback TCP to an echo server, keep-alive, response body of 64b collected | 8.739 µs | 11.86 µs | 0.74 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `composition:drain_framing/prime_H1ClientUpstream/64b` (`proxima-http/benches/bench_h1_client_compare.rs:331`) / `design-favors:incumbent/hyper_SharedHttpClient/64b` (`proxima-http/benches/bench_h1_client_compare.rs:220`) | one h1 GET over loopback TCP to an echo server, keep-alive, response body of 64b drained | 7.966 µs | 11.86 µs | 0.67 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `composition:collect_all/prime_H1ClientUpstream/8192b` (`proxima-http/benches/bench_h1_client_compare.rs:296`) / `design-favors:incumbent/hyper_SharedHttpClient/8192b` (`proxima-http/benches/bench_h1_client_compare.rs:220`) | one h1 GET over loopback TCP to an echo server, keep-alive, response body of 8192b collected | 10.72 µs | 13.86 µs | 0.77 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `composition:drain_framing/prime_H1ClientUpstream/8192b` (`proxima-http/benches/bench_h1_client_compare.rs:331`) / `design-favors:incumbent/hyper_SharedHttpClient/8192b` (`proxima-http/benches/bench_h1_client_compare.rs:220`) | one h1 GET over loopback TCP to an echo server, keep-alive, response body of 8192b drained | 9.204 µs | 13.86 µs | 0.66 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `composition:collect_all/prime_H1ClientUpstream/65536b` (`proxima-http/benches/bench_h1_client_compare.rs:296`) / `design-favors:incumbent/hyper_SharedHttpClient/65536b` (`proxima-http/benches/bench_h1_client_compare.rs:220`) | one h1 GET over loopback TCP to an echo server, keep-alive, response body of 65536b collected | 24.84 µs | 22.59 µs | 1.10 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `composition:drain_framing/prime_H1ClientUpstream/65536b` (`proxima-http/benches/bench_h1_client_compare.rs:331`) / `design-favors:incumbent/hyper_SharedHttpClient/65536b` (`proxima-http/benches/bench_h1_client_compare.rs:220`) | one h1 GET over loopback TCP to an echo server, keep-alive, response body of 65536b drained | 18.67 µs | 22.59 µs | 0.83 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |

The hyper arm is hyper-util's legacy `Client` through proxima's `SharedHttpClient` wrapper (`proxima-http/benches/bench_h1_client_compare.rs:218`), run on tokio; the proxima arm is `H1ClientUpstream`. The proxima code block's `Client::http(..)` front is not in the timed loop.

What proxima adds or lacks for this job:

- Adds: the same `Client` that dials HTTP also dials kafka, dns, mqtt and amqp by swapping `.http(url)` for `.kafka(dsn)` etc. (`examples/protocol_fleet.rs:184,238,302,358`).
- Cargo features: `http-prime-deps` (`./Cargo.toml:650`) is the prime h1 client stack and is in `default` (`./Cargo.toml:554`); `tls` (`./Cargo.toml:629`) enables https upstreams.
- Lacks: you cannot pass a hyper `Request<B>` with your own body type; the request is `Request<Bytes>`. There is no `HttpConnector` to swap: transport is the `.tcp()`, `.udp()`, `.quic()` axes and the `proxy` key (`src/client/transport.rs:59-71`).
- Lacks: the h2 client has no pool field and no config source (`proxima-http/src/http2/client.rs:114-124`).

## Answer table

One row per question. "upstream docs, not verified here" means the incumbent cell was not read in source.

| question | proxima | hyper 1.11.0 |
|---|---|---|
| what is the h1 server entry point | `serve_connection` (`proxima-http/src/http1/serve.rs:202`) and `serve_h1_connection` (`:143`); generic over `futures::io::AsyncRead + AsyncWrite` (`:26,212`) | `hyper::server::conn::http1` (`hyper-1.11.0/src/server/conn/mod.rs:18`; used at `benches/http/h1_vs_hyper.rs:29`); needs an io adapter, `TokioIo` (`:31`) |
| what is the h2 server entry point | `serve_h2_connection` (`proxima-http/src/http2/server.rs:126`), one task per connection (`:18-20`) | `hyper::server::conn::http2` (`hyper-1.11.0/src/server/conn/mod.rs:20`; used at `benches/http/h2_vs_hyper.rs:30,125`) |
| what parses h1 | `httparse` via the `http1_codec` feature (`proxima-protocols/Cargo.toml:225`) | `httparse` behind hyper's feature `http1` (`hyper-1.11.0/Cargo.toml:87-93`) |
| what does h2 framing and HPACK | in-tree `http2_codec` (`proxima-protocols/src/http2_codec/`) and `hpack`, enabled by `http2-native` (`proxima-http/Cargo.toml:168`) | `h2` crate behind hyper's feature `http2` (`hyper-1.11.0/Cargo.toml:94-99`); `h2` 0.4.15 at `./Cargo.lock:2056-2057` |
| does it need tokio | not for `http1-native` and `http2-native` (`proxima-http/src/http2/server.rs:8-16`). `proxima-http`'s own `http2` feature does pull tokio (`proxima-http/Cargo.toml:169`); the root crate's `http2` feature maps to `http2-native` only (`./Cargo.toml:620`) | no runtime in core; the caller supplies one through `hyper::rt` (`hyper-1.11.0/src/rt/`) |
| what h2 settings does the server announce | max_concurrent_streams 100, window 65,535, frame 16,384 (`proxima-http/src/http2/server.rs:76-82`) | upstream docs, not verified here |
| is there h3 | native, feature `http3-native` (`proxima-http/Cargo.toml:178`) | upstream docs, not verified here |
| what is the h1 client | prime-native h1 client: feature `http-prime-deps` enables `proxima-http/http1-stream-client` (`./Cargo.toml:641-652`, `proxima-http/Cargo.toml:140`); it is the default `"http"` backend (`./Cargo.toml:644-646`) | `hyper-util` legacy `Client`; proxima wraps it at `proxima-http/src/http1/shared_http.rs:4-7` |
| what is the h2 client | `H2ClientUpstream` (`proxima-http/src/http2/client.rs:119`) | upstream docs, not verified here |

### What `http-hyper` is for

`http-hyper = ["tokio", "http1", "dep:hyper", "dep:hyper-util", "tokio-runtime"]`
(`./Cargo.toml:695`). It is an opt-out, not a requirement (`./Cargo.toml:691-694`).

| use | where |
|---|---|
| restores the hyper-backed `"http"` upstream (`HttpPipeFactory`) where prime is unavailable or opted out | `./Cargo.toml:691-694`, `src/load.rs:351-362` |
| registers the hyper factory as `"http-tokio"`, chosen per upstream with `"wire":"tokio"` when both wires are built | `src/load.rs:87-99` (alias type), `:363-374` (registration), `:618-621` (selection) |
| gates these comparison benches: `bench_runtime_compat`, `network_throughput`, `h1_vs_hyper`, `h1_streaming`, `h2_vs_hyper`, `h2_vs_pingora`, `h2_tail_vs_incumbents`, `h2_native_vs_h2_crate_alloc`, `h2_runtime_swap`, `h2_tail_scaling`, `h2_tail_multi_conn`, `h2_streaming_responses`, `h1_vs_pingora`, `h1_tail_vs_incumbents` | `./Cargo.toml:1269,1303,1318,1324,1347,1354,1361,1391,1397,1403,1409,1415,1503,1506,1509`; `scripts/bench-vs-hyper.sh:27-34` |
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
| h1_end_to_end, in-process duplex | `proxima::Connection (in-process)` (`benches/http/h1_vs_hyper.rs:113`) | `hyper::server::conn::http1 (duplex transport)` (`benches/http/h1_vs_hyper.rs:76`) | 365 ns (364 ns to 366 ns) | 2.015 µs (1.981 µs to 2.06 µs) | 0.18 | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median with min to max, 100 criterion samples each |
| h1_end_to_end, duplex with async server task | `proxima::Connection (duplex transport, async server task)` (`benches/http/h1_vs_hyper.rs:151`) | `hyper::server::conn::http1 (duplex transport)` (`benches/http/h1_vs_hyper.rs:76`) | 1.333 µs (1.328 µs to 1.401 µs) | 2.015 µs (1.981 µs to 2.06 µs) | 0.66 | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median with min to max, 100 criterion samples each |
| h1_streaming_vs_hyper, duplex | `proxima::Connection streaming (duplex)` (`benches/http/h1_streaming.rs:274`) | `hyper::server::conn::http1 streaming (duplex)` (`benches/http/h1_streaming.rs:208`) | 25.47 µs (21.16 µs to 30.28 µs) | 27.51 µs (19.45 µs to 39.99 µs) | 0.93 | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median with min to max, 100 criterion samples each |
| h1_vs_pingora_loopback, loopback TCP (hyper arm) | `proxima::Connection (loopback)` (`benches/http/h1_vs_pingora.rs:229`) | `hyper::server::conn::http1 (loopback)` (`benches/http/h1_vs_pingora.rs:236`) | 50.78 µs (49.89 µs to 52.08 µs) | 55.23 µs (53.37 µs to 57.77 µs) | 0.92 | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median with min to max, 100 criterion samples each |
| h2_end_to_end_warm, one stream, per request | `proxima::serve_h2_connection (warm)` (`benches/http/h2_vs_hyper.rs:178`) | `hyper::server::conn::http2 (warm)` (`benches/http/h2_vs_hyper.rs:187`) | 52.62 µs (31.03 µs to 57.35 µs) | 38.78 µs (28.29 µs to 58.32 µs) | 1.36 | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median with min to max, 100 criterion samples each |
| h2_vs_pingora_warm, one stream (hyper arm), native server | `proxima::serve_h2_connection (native, warm)` (`benches/http/h2_vs_pingora.rs:277`) | `hyper::http2::Builder (warm)` (`benches/http/h2_vs_pingora.rs:286`) | 39.7 µs (31.3 µs to 51.89 µs) | 35 µs (33.64 µs to 44.64 µs) | 1.13 | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median with min to max, 100 criterion samples each |
| h2_vs_pingora_warm, one stream (hyper arm), external harness | `proxima::serve_h2_connection (external harness, warm)` (`benches/http/h2_vs_pingora.rs:265`) | `hyper::http2::Builder (warm)` (`benches/http/h2_vs_pingora.rs:286`) | 35.33 µs (28.42 µs to 55.32 µs) | 35 µs (33.64 µs to 44.64 µs) | 1.01 | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median with min to max, 100 criterion samples each |
| h2_streaming_responses (RPS and latency percentiles) | `proxima_native (default tokio)` (`benches/http/h2_streaming_responses.rs:344`) | `hyper (default tokio)` (`benches/http/h2_streaming_responses.rs:345`) | rps 6791, p50 79.74 µs, p99 745.5 µs | rps 6660, p50 139 µs, p99 234.9 µs | rps 1.02, p50 0.57, p99 3.17 | higher for RPS, lower for p50/p99/p999 | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median of each metric, one harness run per trial |
| h1_tail_vs_incumbents concurrency=1 | `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) | `hyper` (`benches/http/h1_tail_vs_incumbents.rs:303`) | p50 7.05 us, p99 9.80 us | p50 8.40 us, p99 11.08 us | p50 0.84, p99 0.88 | higher for RPS, lower for percentiles | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 398437 / 346543, 3 s window |
| h1_tail_vs_incumbents concurrency=10 | `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) | `hyper` (`benches/http/h1_tail_vs_incumbents.rs:303`) | p50 35.33 us, p99 56.29 us | p50 42.53 us, p99 66.88 us | p50 0.83, p99 0.84 | higher for RPS, lower for percentiles | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 841589 / 700898, 3 s window |
| h1_tail_vs_incumbents concurrency=100 | `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) | `hyper` (`benches/http/h1_tail_vs_incumbents.rs:303`) | p50 351.49 us, p99 552.96 us | p50 414.72 us, p99 657.41 us | p50 0.85, p99 0.84 | higher for RPS, lower for percentiles | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 838099 / 712834, 3 s window |
| h2_tail_vs_incumbents concurrency=1 | `proxima_native` (`benches/http/h2_tail_vs_incumbents.rs:287`) | `hyper` (`benches/http/h2_tail_vs_incumbents.rs:288`) | p50 12.00 us, p99 16.34 us | p50 14.47 us, p99 18.22 us | p50 0.83, p99 0.90 | higher for RPS, lower for percentiles | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 244190 / 203801, 3 s window |
| h2_tail_vs_incumbents concurrency=10 | `proxima_native` (`benches/http/h2_tail_vs_incumbents.rs:287`) | `hyper` (`benches/http/h2_tail_vs_incumbents.rs:288`) | p50 56.29 us, p99 101.69 us | p50 58.24 us, p99 98.56 us | p50 0.97, p99 1.03 | higher for RPS, lower for percentiles | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 522152 / 533806, 3 s window |
| h2_tail_vs_incumbents concurrency=100 | `proxima_native` (`benches/http/h2_tail_vs_incumbents.rs:287`) | `hyper` (`benches/http/h2_tail_vs_incumbents.rs:288`) | p50 459.01 us, p99 742.40 us | p50 406.78 us, p99 795.65 us | p50 1.13, p99 0.93 | higher for RPS, lower for percentiles | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 657096 / 717032, 3 s window |
| h2_tail_scaling streams=1, default tokio | `proxima_native_default_tokio` (`benches/http/h2_tail_scaling.rs:338`) | `hyper_default_tokio` (`benches/http/h2_tail_scaling.rs:356`) | 32.55 µs | 39.37 µs | 0.83 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2_tail_scaling streams=1, per-core runtime | `proxima_native_per_core` (`benches/http/h2_tail_scaling.rs:347`) | `hyper_default_tokio` (`benches/http/h2_tail_scaling.rs:356`) | 31.44 µs | 39.37 µs | 0.80 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2_tail_scaling streams=10, default tokio | `proxima_native_default_tokio` (`benches/http/h2_tail_scaling.rs:338`) | `hyper_default_tokio` (`benches/http/h2_tail_scaling.rs:356`) | 82.09 µs | 104 µs | 0.79 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2_tail_scaling streams=10, per-core runtime | `proxima_native_per_core` (`benches/http/h2_tail_scaling.rs:347`) | `hyper_default_tokio` (`benches/http/h2_tail_scaling.rs:356`) | 81.64 µs | 104 µs | 0.78 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2_tail_scaling streams=100, default tokio | `proxima_native_default_tokio` (`benches/http/h2_tail_scaling.rs:338`) | `hyper_default_tokio` (`benches/http/h2_tail_scaling.rs:356`) | 533.2 µs | 626.4 µs | 0.85 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2_tail_scaling streams=100, per-core runtime | `proxima_native_per_core` (`benches/http/h2_tail_scaling.rs:347`) | `hyper_default_tokio` (`benches/http/h2_tail_scaling.rs:356`) | 535.1 µs | 626.4 µs | 0.85 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2_tail_multi_conn connections=1, default tokio (p50, p99, p999) | `proxima_native_default_tokio` (`benches/http/h2_tail_multi_conn.rs:459`) | `hyper_default_tokio` (`benches/http/h2_tail_multi_conn.rs:478`) | p50 417 µs; p99 574.5 µs; p999 624.1 µs | p50 124.7 µs; p99 221.8 µs; p999 250.8 µs | p50 3.34; p99 2.59; p999 2.49 | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median of the steady phase from each trial's phased tail table (harness percentiles, not criterion) |
| h2_tail_multi_conn connections=1, per-core runtime (p50, p99, p999) | `proxima_native_per_core` (`benches/http/h2_tail_multi_conn.rs:469`) | `hyper_default_tokio` (`benches/http/h2_tail_multi_conn.rs:478`) | p50 442.9 µs; p99 647.7 µs; p999 725.5 µs | p50 124.7 µs; p99 221.8 µs; p999 250.8 µs | p50 3.55; p99 2.92; p999 2.89 | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median of the steady phase from each trial's phased tail table (harness percentiles, not criterion) |
| h2_tail_multi_conn connections=4, default tokio (p50, p99, p999) | `proxima_native_default_tokio` (`benches/http/h2_tail_multi_conn.rs:459`) | `hyper_default_tokio` (`benches/http/h2_tail_multi_conn.rs:478`) | not a latency (iter_custom percentile / iters) | not a latency (iter_custom percentile / iters) | n/a | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | cite benches/http/h2_tail_multi_conn.rs:386-395; the log prints the harness percentiles only at conn=1 and conn=64 |
| h2_tail_multi_conn connections=4, per-core runtime (p50, p99, p999) | `proxima_native_per_core` (`benches/http/h2_tail_multi_conn.rs:469`) | `hyper_default_tokio` (`benches/http/h2_tail_multi_conn.rs:478`) | not a latency (iter_custom percentile / iters) | not a latency (iter_custom percentile / iters) | n/a | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | cite benches/http/h2_tail_multi_conn.rs:386-395; the log prints the harness percentiles only at conn=1 and conn=64 |
| h2_tail_multi_conn connections=16, default tokio (p50, p99, p999) | `proxima_native_default_tokio` (`benches/http/h2_tail_multi_conn.rs:459`) | `hyper_default_tokio` (`benches/http/h2_tail_multi_conn.rs:478`) | not a latency (iter_custom percentile / iters) | not a latency (iter_custom percentile / iters) | n/a | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | cite benches/http/h2_tail_multi_conn.rs:386-395; the log prints the harness percentiles only at conn=1 and conn=64 |
| h2_tail_multi_conn connections=16, per-core runtime (p50, p99, p999) | `proxima_native_per_core` (`benches/http/h2_tail_multi_conn.rs:469`) | `hyper_default_tokio` (`benches/http/h2_tail_multi_conn.rs:478`) | not a latency (iter_custom percentile / iters) | not a latency (iter_custom percentile / iters) | n/a | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | cite benches/http/h2_tail_multi_conn.rs:386-395; the log prints the harness percentiles only at conn=1 and conn=64 |
| h2_tail_multi_conn connections=64, default tokio (p50, p99, p999) | `proxima_native_default_tokio` (`benches/http/h2_tail_multi_conn.rs:459`) | `hyper_default_tokio` (`benches/http/h2_tail_multi_conn.rs:478`) | p50 788 µs; p99 1.177 ms; p999 1.29 ms | p50 901.1 µs; p99 1.402 ms; p999 1.491 ms | p50 0.87; p99 0.84; p999 0.87 | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median of the steady phase from each trial's phased tail table (harness percentiles, not criterion) |
| h2_tail_multi_conn connections=64, per-core runtime (p50, p99, p999) | `proxima_native_per_core` (`benches/http/h2_tail_multi_conn.rs:469`) | `hyper_default_tokio` (`benches/http/h2_tail_multi_conn.rs:478`) | p50 614.4 µs; p99 1.245 ms; p999 1.435 ms | p50 901.1 µs; p99 1.402 ms; p999 1.491 ms | p50 0.68; p99 0.89; p999 0.96 | lower | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median of the steady phase from each trial's phased tail table (harness percentiles, not criterion) |
| h2_per_core_vs_hyper_pingora, per request | `proxima_native_per_core` (`benches/h2_runtime_swap.rs:410`) | `hyper_default_tokio` (`benches/h2_runtime_swap.rs:419`) | 27.02 µs | 39.96 µs | 0.68 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2_load_5way, per request, proxima on prime | `proxima_on_prime` (`benches/h2_runtime_swap.rs:498`) | `tokio_hyper` (`benches/h2_runtime_swap.rs:464`) | 33.23 µs | 35.41 µs | 0.94 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2_load_5way, per request, proxima on tokio | `proxima_on_tokio` (`benches/h2_runtime_swap.rs:474`) | `tokio_hyper` (`benches/h2_runtime_swap.rs:464`) | 29.8 µs | 35.41 µs | 0.84 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2_load_5way, per request, proxima on flume | `proxima_on_flume` (`benches/h2_runtime_swap.rs:485`) | `tokio_hyper` (`benches/h2_runtime_swap.rs:464`) | 30.46 µs | 35.41 µs | 0.86 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h2 allocations per request, native codec | `proxima_native` (`benches/http/h2_native_vs_h2_crate_alloc.rs:275`) | `hyper_http2` (`benches/http/h2_native_vs_h2_crate_alloc.rs:276`) | 18.0 | 16.0 | 1.12 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | one 3 s window |
| h2 bytes per request, native codec | `proxima_native` (`benches/http/h2_native_vs_h2_crate_alloc.rs:275`) | `hyper_http2` (`benches/http/h2_native_vs_h2_crate_alloc.rs:276`) | 4432 | 2006 | 2.21 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | one 3 s window |
| h2 allocations per request, `h2` crate server | `proxima_h2_crate` (`benches/http/h2_native_vs_h2_crate_alloc.rs:274`) | `hyper_http2` (`benches/http/h2_native_vs_h2_crate_alloc.rs:276`) | 15.0 | 16.0 | 0.94 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | one 3 s window |
| h2 bytes per request, `h2` crate server | `proxima_h2_crate` (`benches/http/h2_native_vs_h2_crate_alloc.rs:274`) | `hyper_http2` (`benches/http/h2_native_vs_h2_crate_alloc.rs:276`) | 1677 | 2006 | 0.84 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | one 3 s window |
| compat_libs_single_stream, default tokio | `proxima_default_tokio` (`benches/bench_compat_libraries.rs:633`) | `hyper_default_tokio` (`benches/bench_compat_libraries.rs:609`) | 27.43 µs | 33.69 µs | 0.81 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_single_stream, current thread | `proxima_current_thread` (`benches/bench_compat_libraries.rs:640`) | `hyper_current_thread` (`benches/bench_compat_libraries.rs:613`) | 29.87 µs | 36.09 µs | 0.83 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_single_stream, prime compat | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:647`) | `hyper_prime_compat` (`benches/bench_compat_libraries.rs:617`) | 26.12 µs | 30.07 µs | 0.87 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_h2_fanin, default tokio | `proxima_default_tokio` (`benches/bench_compat_libraries.rs:721`) | `hyper_default_tokio` (`benches/bench_compat_libraries.rs:697`) | 160.5 µs | 219.2 µs | 0.73 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_h2_fanin, current thread | `proxima_current_thread` (`benches/bench_compat_libraries.rs:728`) | `hyper_current_thread` (`benches/bench_compat_libraries.rs:701`) | 162.6 µs | 150.9 µs | 1.08 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_h2_fanin, prime compat | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:735`) | `hyper_prime_compat` (`benches/bench_compat_libraries.rs:705`) | 160.9 µs | 156.6 µs | 1.03 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_multicore_fanin, multi-thread | `proxima_multi_thread` (`benches/bench_compat_libraries.rs:1208`) | `hyper_multi_thread` (`benches/bench_compat_libraries.rs:1184`) | 101.7 µs | 149 µs | 0.68 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_multicore_fanin, per core | `proxima_per_core` (`benches/bench_compat_libraries.rs:1215`) | `hyper_per_core` (`benches/bench_compat_libraries.rs:1188`) | 104.3 µs | 108.4 µs | 0.96 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_multicore_fanin, prime compat | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:1222`) | `hyper_prime_compat` (`benches/bench_compat_libraries.rs:1192`) | 105.9 µs | 108.5 µs | 0.98 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_multicore_fanin_reuseport, per core | `proxima_reuseport_per_core` (`benches/bench_compat_libraries.rs:1604`) | `hyper_reuseport_per_core` (`benches/bench_compat_libraries.rs:1590`) | 109.7 µs | 106.2 µs | 1.03 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| compat_libs_multicore_fanin_reuseport, prime compat | `proxima_reuseport_prime_compat` (`benches/bench_compat_libraries.rs:1608`) | `hyper_reuseport_prime_compat` (`benches/bench_compat_libraries.rs:1592`) | 96.3 µs | 113.3 µs | 0.85 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 criterion samples |
| h1_client_e2e (client, one row per body size label), collect_all | `composition:collect_all/prime_H1ClientUpstream` (`proxima-http/benches/bench_h1_client_compare.rs:296`) | `design-favors:incumbent/hyper_SharedHttpClient` (`proxima-http/benches/bench_h1_client_compare.rs:220`) | 64b 8.739 µs; 8192b 10.72 µs; 65536b 24.84 µs | 64b 11.86 µs; 8192b 13.86 µs; 65536b 22.59 µs | 64b 0.74; 8192b 0.77; 65536b 1.10 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h1_client_e2e (client, one row per body size label), drain_framing | `composition:drain_framing/prime_H1ClientUpstream` (`proxima-http/benches/bench_h1_client_compare.rs:331`) | `design-favors:incumbent/hyper_SharedHttpClient` (`proxima-http/benches/bench_h1_client_compare.rs:220`) | 64b 7.966 µs; 8192b 9.204 µs; 65536b 18.67 µs | 64b 11.86 µs; 8192b 13.86 µs; 65536b 22.59 µs | 64b 0.67; 8192b 0.66; 65536b 0.83 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |

## Run it

Wrapper: runs `h1_vs_hyper`, `h2_vs_hyper`, `h1_streaming` and `h2_streaming_responses`, the four workloads in its header comment (`scripts/bench-vs-hyper.sh:10-13`), writes `RESULTS_bench-vs-hyper_<platform>.md` in `benches` (`:42`) and stamps a provenance block (UTC date, machine, load average, commit, rustc) into it (`:117`, `scripts/_bench-common.sh:202-235`). That block fills the date, machine and commit cells. `TRIALS=5` gives 5-trial medians (`scripts/bench-vs-hyper.sh:19`, `:35`) and fills the runs cell. Criterion output is read from `${CARGO_TARGET_DIR:-target}/criterion` (`:43`). The results parse reads the criterion groups `h1_end_to_end`, `h2_end_to_end_warm` and `h1_streaming_vs_hyper`, each passed to `criterion_rows` (`:144`, `:152`, `:162`); the h1 streaming p50, p99 and p999 and the phased tail for the `hyper::http1 streaming` and `proxima::Connection streaming` arms come from the per-bench log under the script's `LOGS_DIR` (`:44`, `:161`, `:167-178`). `h2_streaming_responses` runs through `run_bench` (`:186`) and has no criterion parse: its HDR lines are read from that bench's log (`:188`) into a table and a phased tail for the arms `proxima_native (default tokio)`, `hyper (default tokio)` and `pingora (default tokio)` (`:189-213`).

```sh
TRIALS=5 scripts/bench-vs-hyper.sh
```

The script passes `http1,http2,tcp,runtime-tokio,runtime-prime-full,tls,http-hyper` (`scripts/bench-vs-hyper.sh:34`). Its comment at `:27-33` records that an earlier `|| true` swallowed a missing-feature error. A failed bench is now recorded by `run_bench_logged` (`scripts/_bench-common.sh:178-187`) and the script exits 1 at the end through `report_bench_failures` (`scripts/bench-vs-hyper.sh:218`; `scripts/_bench-common.sh:189-196`), but the results file is still written first, so when a results cell stays `pending`, read the per-bench log under `LOGS_DIR`.

Rows the wrapper does not run, from the repo root:

| rows | command | required-features |
|---|---|---|
| `h1_vs_pingora_loopback` hyper arm | `cargo bench --bench h1_vs_pingora --features http-hyper` | `./Cargo.toml:1497` |
| `h2_vs_pingora_warm` hyper arm | `cargo bench --bench h2_vs_pingora --features http2,tls,http-hyper` | `./Cargo.toml:1354` |
| `h1_tail_vs_incumbents` | `cargo bench --bench h1_tail_vs_incumbents --features http-hyper` | `./Cargo.toml:1503` |
| `h2_tail_vs_incumbents` | `cargo bench --bench h2_tail_vs_incumbents --features http2,tls,http-hyper` | `./Cargo.toml:1361` |
| `h2_tail_scaling` | `cargo bench --bench h2_tail_scaling --features http2,runtime-tokio,http-hyper` | `./Cargo.toml:1403` |
| `h2_tail_multi_conn` | `cargo bench --bench h2_tail_multi_conn --features http2,runtime-tokio,http-hyper` | `./Cargo.toml:1409` |
| `h2_per_core_vs_hyper_pingora`, `h2_load_5way` | `cargo bench --bench h2_runtime_swap --features http2,runtime-tokio,runtime-prime-executor,runtime-prime-inbox-alloc,runtime-prime-reactor,runtime-prime-bgpool,http-hyper` | `./Cargo.toml:1397` |
| `h2_native_vs_h2_crate_alloc` (allocations and bytes per request) | `cargo bench --bench h2_native_vs_h2_crate_alloc --features http2,tokio,http-hyper` | `./Cargo.toml:1391` |
| `compat_libs_*` | `scripts/bench-tokio-compat.sh` (no `TRIALS` support; its provenance block fills date, machine and commit; its results file parses `compat_libs_single_stream`, `compat_libs_h2_fanin` and `compat_libs_multicore_fanin` only, `scripts/bench-tokio-compat.sh:76-131`, so the `_reuseport` rows come from the criterion output) or `cargo bench --bench bench_compat_libraries --features runtime-tokio,runtime-prime-executor,runtime-prime-inbox-alloc,runtime-prime-reactor,runtime-prime-bgpool,prime-tokio-compat,http2,tcp,http1` | `./Cargo.toml:1274` |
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
| runtime | chosen by the caller; prime is the default build, tokio is opt-in (`./Cargo.toml:532-544`) | chosen by the caller through `hyper::rt` |
| dispatch | each h2 stream is one `Pipe::call` (`proxima-http/src/http2/server.rs:122-124`) | upstream docs, not verified here |
