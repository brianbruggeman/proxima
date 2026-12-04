# proxima vs h3, h3-quinn and quinn

Counterpart of the `h3` + `h3-quinn` + `quinn` stack: proxima's native sans-IO
QUIC (`proxima-protocols::quic`), HTTP/3 + QPACK (`proxima-protocols::http3_codec`)
and the `proxima-quic` facade. proxima still ships the quinn path behind
`http3-quinn-compat` as the comparison baseline. This page holds no recorded
number from an earlier run. The Measured table is filled from the linux run of commit 930bb0fcb18 (i7-9700K 8 cores, Linux 7.3.5-zen1, 2026-12-03 to 2026-12-04).
Cells that are not a latency say so.

## Use it

You know the `h3` stack: `h3` speaks HTTP/3 over any QUIC connection that implements its `quic` traits, `h3-quinn` adapts a `quinn::Connection` to those traits, and `quinn` is the QUIC endpoint under both. You build the endpoint, wrap the connection, then run an `h3` server or client over it. proxima ships its own QUIC and HTTP/3, so the same two jobs, an HTTP/3 server and an HTTP/3 client, need no `quinn`, `h3` or `h3-quinn`. This section does each job with the incumbent's doc example first and proxima's code second. Every proxima block is copied from an in-tree example or test, and the citation under it gives the file and lines. `// ...` marks lines left out. The incumbent's doc examples have their `//!` and `///` prefixes removed and nothing else changed.

In HTTP/3 the wire is chosen by transport, not by a separate name. proxima's builder has no `.h3()`; `.quic()` on the builder selects HTTP/3 (`docs/tutorials/07-sugar-composition.md:116-143`, the reader-facing rule; `examples/sugar_composition.rs:135-138`).

### 1. An HTTP/3 server

h3: the registry copy of `h3` 0.0.8 shows how to accept requests on a QUIC connection `conn` you already have. It does not show how to make the endpoint: `h3-quinn` 0.0.10 has no example, and the `h3` server doc links to a GitHub file instead (`h3-0.0.8/src/server/mod.rs:47-48`). `h3_quinn::Connection::new(conn: quinn::Connection)` is the adapter (`h3-quinn-0.0.10/src/lib.rs:51-53`).

```rust
async fn doc<C>(conn: C)
where
C: h3::quic::Connection<bytes::Bytes> + 'static,
<C as h3::quic::OpenStreams<bytes::Bytes>>::BidiStream: Send + 'static
{
    let mut server_builder = h3::server::builder();
    // Build the Connection
    let mut h3_conn = server_builder.build(conn).await.unwrap();
    loop {
        // Accept incoming requests
        match h3_conn.accept().await {
            Ok(Some(resolver)) => {
                // spawn a new task to handle the request
                tokio::spawn(async move {
                    // get the request
                    let (req, mut stream) = resolver.resolve_request().await.unwrap();
                    // build a http response
                    let response = http::Response::builder().status(http::StatusCode::OK).body(()).unwrap();
                    // send the response to the wire
                    stream.send_response(response).await.unwrap();
                    // send some date
                    stream.send_data(bytes::Bytes::from("test")).await.unwrap();
                    // finnish the stream
                    stream.finish().await.unwrap();
                });
            }
            Ok(None) => {
                // break if no Request is accepted
                break;
            }
            Err(err) => {
                break;
            }
        }
    }
}
```

Source: h3 `h3::quic::Connection` (`h3-0.0.8/src/server/mod.rs:9-44`).

proxima: `.quic()` binds a UDP socket and runs the native HTTP/3 stack. The handler is the same kind of pipe as every other proxima listener. The two `spec` keys make the listener mint a throwaway self-signed certificate for `localhost`; they are for development:

```rust
struct FixedOk;

impl SendPipe for FixedOk {
    type In = Request<Bytes>;
    type Out = Response<Bytes>;
    type Err = ProximaError;

    async fn call(&self, _request: Request<Bytes>) -> Result<Response<Bytes>, ProximaError> {
        Ok(Response::ok("sugar-composition-ok"))
    }
}
// ...
    let server_3 = Listener::builder()
        .bind(bind_3)
        .quic()
        .spec("dev_self_signed", json!(true))
        .spec("dev_sans", json!(["localhost"]))
        .handle(into_handle(FixedOk))
        .serve()
        .await?;
```

Source: `FixedOk` (`examples/sugar_composition.rs:36-134`). Run: `cargo run --example sugar_composition --features "http1-native,tls,http3,kafka-listener,dns-listener"`, as the header of `sugar_composition` gives it (`sugar_composition`, `examples/sugar_composition.rs:21-22`). Feature `http3` is in `default` (`"http2", "http3"`, `./Cargo.toml:546`) and is `quic-native` plus `proxima-http/http3-native` (`./Cargo.toml:622`).

The registry form, without the builder, is the bench server: it registers `H3NativeListenProtocol` in a `ListenRegistry` and attaches the handler to a `ListenerSpec` (`H3NativeListenProtocol`, `examples/bench_server_h3.rs:12-62`). Run: `cargo run --release --example bench_server_h3 --features http3,tracing-init,http-prime-deps -- 127.0.0.1:8094` (the manifest's list, `bench_server_h3`, `./Cargo.toml:1885-1891`). The example's own header says `--features scheduler` (`examples/bench_server_h3.rs:6`), and `grep -nE '^scheduler *=' Cargo.toml` finds no such feature.

Microbench: the older h3 listener benches (`h3_tail_scaling`, `h3_tail_multi_conn`, `h3_runtime_swap`) time proxima only (`benches/http/h3_tail_scaling.rs:12`); the row below has both servers.

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `h3_jobs/server_fixed_200/proxima` (`benches/http/h3_jobs.rs:208-225`, timed span `:215-218`) / `h3_jobs/server_fixed_200/h3_quinn` (same closure, `benches/http/h3_jobs.rs:208-225`; `h3` + `h3-quinn` + `quinn` server, `:101-145`) | one GET on a warm connection from the incumbent's own client, request start to response status 200; the body is drained after the timer stops (`benches/http/h3_jobs.rs:17-18`) | 47.761 µs | 39.448 µs | 1.21 (lower is better; proxima is slower) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |

Both ranges are inside ±15% (proxima 47.356-48.283 µs, incumbent 38.889-40.080 µs) and do not overlap, so on this run the native listener is about 21% slower than the `h3-quinn` server (run of 2026-12-04, i7-9700K 8 cores, Linux 7.3.5-zen1, commit 75a16b1baea). The bench header marks the job design-favors incumbent: the client is the incumbent's own stack on a warm connection (`benches/http/h3_jobs.rs:13-15`). Parity is asserted before timing, same status and same body (`benches/http/h3_jobs.rs:23`).

### 2. An HTTP/3 client

h3: open a request on a `SendRequest`, finish the send side, read the response. The connection driver runs on its own task:

```rust
// Prepare the HTTP request to send to the server
let request = Request::get("https://www.example.com/").body(())?;

// Send the request to the server
let mut req_stream: RequestStream<_, _> = send_request.send_request(request).await?;
// Don't forget to end up the request by finishing the send stream.
req_stream.finish().await?;
// Receive the response
let response: Response<()> = req_stream.recv_response().await?;
```
```rust
// Run the driver on a different task
tokio::spawn(async move {
    future::poll_fn(|cx| connection.poll_close(cx)).await;
    Ok::<(), Box<dyn std::error::Error + Send + Sync>>(())
})
```

Source: h3 `Request::get` (`h3-0.0.8/src/client/connection.rs:59-67`), h3 `poll_close` (`h3-0.0.8/src/client/connection.rs:299-303`).

proxima: the universal `Client` takes the h3 endpoint as a spec. `insecure` trusts the listener's development certificate. The test builds the client, calls, and reads the body:

```rust
    let (status, body) = futures::executor::block_on(async {
        let client = proxima::Client::from_value(serde_json::json!({
            "type": "h3-native",
            "addr": bound.to_string(),
            "server_name": "localhost",
            "insecure": true,
        }))
        .expect("build client");
        let response = client.call("GET", "/").send().await.expect("send");
        let status = response.status();
        let body = response.bytes().await.expect("bytes");
        (status, body)
    });
```

Source: `Client::from_value` (`tests/e2e/native_upstream_socket.rs:362-374`). Run: `cargo test -p proxima-lib --test e2e --features h3-native-upstream native_h3_via_client_spec_round_trips`. The file is gated on feature `h3-native-upstream` (`tests/e2e/native_upstream_socket.rs:15`), which is default off and tokio-free (`Default off`, `./Cargo.toml:852-855`); it is defined at `./Cargo.toml:857`. The comment above the test calls this the "sane semantic client" path (`tests/e2e/native_upstream_socket.rs:352-356`).

The lower-level client is `H3NativeUpstream`, a `SendPipe` (`H3NativeUpstream::with_client_config`, `tests/e2e/native_upstream_socket.rs:182-196`). It needs a rustls client config that offers ALPN `h3` (`alpn_protocols`, `tests/e2e/native_upstream_socket.rs:115`) and, in that test, a prime worker to run on.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `native_warm` (`benches/h3_native_vs_quinn.rs:104`) / `quinn_warm` (`benches/h3_native_vs_quinn.rs:105`); `H3NativeUpstream` against quinn `Http3Upstream` | one h3 request on a reused connection, mean per call | 402.4 µs | 689.9 µs | 0.58 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | n=6 warm calls, mean (min 349.9 µs, max 507.0 µs native; 546.3 µs, 971.7 µs quinn) |
| `native_cold` (`benches/h3_native_vs_quinn.rs:106`) / `quinn_cold` (`benches/h3_native_vs_quinn.rs:107`) | one h3 request on a fresh upstream per call, mean; the bench says COLD is not a verdict (`benches/h3_native_vs_quinn.rs:127`) | 5275.1 µs | 6856.6 µs | 0.77 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | n=50 cold calls |
| `h3_upstream_proxima/call` (`benches/bench_h3_upstream.rs:230`) / `h3_upstream_parity/call` (`benches/bench_h3_upstream.rs:303`); the incumbent arm is the `h3` plus `h3-quinn` crates called directly | one h3 call over quinn, both arms on quinn | 43.2 µs | 44.16 µs | 0.98 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |

Quinn is the transport for the incumbent arms; the native arm replaces quinn too, so the warm and cold rows time the whole client stack, not the h3 layer alone.

### 3. The incumbent client against a proxima server

If you keep `h3` + `h3-quinn` on the client side, they talk to the proxima server as they would to any HTTP/3 server. This is proxima's own interop test, and it also shows the `h3-quinn` glue the registry copy leaves out:

```rust
    let server = Listener::builder()
        .bind(bound)
        .quic()
        .spec("dev_self_signed", serde_json::json!(true))
        .spec("dev_sans", serde_json::json!(["localhost"]))
        .handle(dispatch)
        .serve()
        .await
        .expect("Listener::builder().quic() serve");

    // No bind-wait sleep here either: quinn PTO-retransmits its Initial for
    // up to 30s (same rationale as `h3_native_listener_round_trip` above).
    let mut client_endpoint = quinn::Endpoint::client((Ipv4Addr::UNSPECIFIED, 0).into()).unwrap();
    client_endpoint.set_default_client_config(client_config());

    let connecting = client_endpoint.connect(bound, "localhost").unwrap();
    let connection = connecting.await.unwrap();

    let h3_conn = h3_quinn::Connection::new(connection);
    let (mut driver, mut send_request) = h3::client::builder()
        .build::<_, _, Bytes>(h3_conn)
        .await
        .unwrap();

    let driver_task = tokio::spawn(async move {
        let _ = std::future::poll_fn(|cx| driver.poll_close(cx)).await;
    });

    let req = http::Request::builder()
        .method("GET")
        .uri(format!("https://localhost:{}/", bound.port()))
        .body(())
        .unwrap();
    let mut stream = send_request.send_request(req).await.unwrap();
    stream.finish().await.unwrap();

    let response = stream.recv_response().await.unwrap();
    assert_eq!(response.status(), 200);
```

Source: `Listener::builder` (`tests/e2e/listener_h3_native.rs:222-259`). Run: `cargo test -p proxima-lib --test e2e --features http3-quinn-compat listener_builder_h3_serves_a_real_h3_client`. The file is gated on feature `http3` (`tests/e2e/listener_h3_native.rs:25`); the client half needs `quinn`, `h3` and `h3-quinn`, which are optional dependencies (`h3`, `./Cargo.toml:384`; `h3-quinn`, `./Cargo.toml:386`) pulled by `http3-quinn-compat` (`http3-quinn-compat`, `./Cargo.toml:982`).

Microbench: the client arms in `h3_native_vs_quinn` dial their own upstream, not a proxima listener from the incumbent client; this row does.

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `h3_jobs/quinn_client/proxima_server` (`benches/http/h3_jobs.rs:255-266`) / `h3_jobs/quinn_client/h3_quinn_server` (same closure, `benches/http/h3_jobs.rs:255-266`) | one GET from the `h3` + `h3-quinn` client on a warm connection against each server, send to last body byte, status 200 and body bytes asserted inside the timed closure (`benches/http/h3_jobs.rs:239,261-263`) | 50.345 µs | 44.841 µs | 1.12 (lower is better; proxima is slower) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |

Both ranges are inside ±15% (proxima 48.955-51.899 µs, incumbent 43.553-46.048 µs) and do not overlap: the proxima server is about 12% slower for the incumbent's client, over the whole request (run of 2026-12-04, i7-9700K 8 cores, Linux 7.3.5-zen1, commit 75a16b1baea).

### What proxima adds and lacks for these jobs

Lacks, in the order it hurts:

- **No stand-alone HTTP/3 client example.** The client above is a test, and the server is inside a multi-protocol example. The missing examples are an `h3_server` and an `h3_client` under `examples/`.
- **No send through `Client::builder().http(url).quic()`.** The tutorial says that spelling dials h3 (`docs/tutorials/07-sugar-composition.md:143`), but no example or test in the tree sends a request that way (no `.quic()` in `tests` or `examples` follows a `Client::builder()`); the tested client path is the `{"type":"h3-native"}` spec above.
- **No WebTransport.** `h3` 0.0.8 has a `webtransport` module (`h3-0.0.8/src/webtransport`), and `grep -rli webtransport proxima-http/src proxima-protocols/src proxima-quic/src src` finds nothing in proxima.
- **Buffered handlers.** `h3` hands you the stream: `send_response`, `send_data` and `finish` on the server (`send_data`, `h3-0.0.8/src/server/mod.rs:28-32`), and `send_trailers` on the client (`send_trailers`, `h3-0.0.8/src/client/connection.rs:95`). A proxima handler returns a `Response<Bytes>`, as on the h2 page.
- **No example of an h3 listener with a real certificate.** The listener reads `cert_path` and `key_path` spec keys (`cert_path`, `proxima-http/src/http3/native/listen.rs:1246`; `key_path`, `proxima-http/src/http3/native/listen.rs:1251`), but every in-tree h3 server above uses `dev_self_signed`. The missing example is an h3 server that sets those two keys.

Adds:

- **No quinn in the default build.** `http3` is native. quinn sits behind `quic` (`quic`, `./Cargo.toml:971`) and `http3-quinn-compat` (`http3-quinn-compat`, `./Cargo.toml:982`), and neither is in `default` (`./Cargo.toml:533-555`). The quinn path is kept as the comparison baseline.
- **One builder for every wire.** `.quic()` is h3, `.h2()` is h2c, `.any()` sniffs h1 and h2, and `.tls(..)` decorates (see [proxima-vs-axum.md](proxima-vs-axum.md) and [proxima-vs-h2.md](proxima-vs-h2.md)).
- **A named failure for a composition that has no meaning.** `.kafka(..).quic()` and `.grpc().quic()` are `ProximaError::Config` at `.serve()`, not a silent fallback (`ProximaError::Config`, `examples/sugar_composition.rs:14`; `.quic()`, `docs/tutorials/07-sugar-composition.md:205-267`).
- **No separate connection driver task** in the proxima client test (`tests/e2e/native_upstream_socket.rs:362-374`); the `h3` client needs one (`poll_close`, `h3-0.0.8/src/client/connection.rs:299-303`).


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
| default build | `http3` = `quic-native` + `proxima-http/http3-native`, `./Cargo.toml:622`; listed in `default` (`./Cargo.toml:533`, entry `:546`) | n/a |
| can I still use quinn | yes: `quic` (`./Cargo.toml:971`), `quinn-compat = ["quic"]` (`:978`), `http3-quinn-compat` (`:982`); `proxima-quic` feature `quinn-compat` (`proxima-quic/Cargo.toml:31`) | n/a |
| QUIC state machine | sans-IO, "No `async`. No `tokio`. No `std::net`", `proxima-protocols/src/quic/mod.rs:1-7` | quinn-proto 0.11.16: "fully deterministic ... no networking code", `quinn-proto-0.11.16/src/lib.rs:3-4`; `Endpoint::handle` `quinn-proto-0.11.16/src/endpoint.rs:146`, `Connection::poll_transmit` `quinn-proto-0.11.16/src/connection/mod.rs:452` |
| socket and runtime | `proxima-quic` facade over a UDP socket, `poll_*` methods, prime in production, tokio behind `tokio-compat`, `proxima-quic/src/native.rs:1-14`; `proxima-quic/Cargo.toml:25-27` | quinn 0.11.11 defaults to `runtime-tokio` plus `rustls-ring`, `quinn-0.11.11/Cargo.toml:54-60` |
| HTTP/3 layer | `proxima-protocols/src/http3_codec/` (frame, QPACK, client, server), sans-IO, `http3_codec/mod.rs:1-11`, no `async` (`:7`) | h3 0.0.8, "An async HTTP/3 implementation", `h3-0.0.8/Cargo.toml:27` |
| glue to QUIC | in-tree: `proxima-http` features `http3-native`, `proxima-http/Cargo.toml:178-182` | h3-quinn 0.0.10, "QUIC transport implementation based on Quinn", `h3-quinn-0.0.10/Cargo.toml:24` |
| quinn-compat needs tokio | yes, `quic` requires `tokio` (`./Cargo.toml:971`) | quinn requires `runtime-tokio` for the proxima build (`./Cargo.toml:352`) |
| `no_std` | codec leaves are tier-3 per the module docs, `quic/mod.rs:12,54-56`, `http3_codec/mod.rs:12,34-36` | not verified here |
| optional deps in root crate | `quinn` `./Cargo.toml:352`, `h3` `:384`, `quinn-proto` `:385`, `h3-quinn` `:386` | n/a |

## Measured

No number on this page comes from an old run. Every cell with a data line is filled; a cell reads `not a latency` where the criterion estimate is a percentile divided by the iteration count.
The commands under Run it produced them; each row carries
the date, machine, commit and run count of that run. Ratio is proxima over
incumbent. Lower is better in every time row. Each arm cite is the `file:line`
of the proxima arm and the incumbent arm.

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| h3 client, WARM, one reused connection: `H3NativeUpstream` / quinn `Http3Upstream`: `native_warm` (`benches/h3_native_vs_quinn.rs:104`) / `quinn_warm` (`:105`) | 402.4 µs | 689.9 µs | 0.58 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | n=6 warm calls, mean of per-call times |
| h3 client, COLD, fresh upstream per call (`h3_native_vs_quinn.rs:106` / `:107`); the bench says COLD is "NOT a verdict" (`:127`) | 5275.1 µs | 6856.6 µs | 0.77 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | n=50 cold calls, mean of per-call times |
| `Http3Upstream::call` / direct `h3` `send_request`, both on quinn (`benches/bench_h3_upstream.rs:230` / `:303`) | 43.2 µs | 44.16 µs | 0.98 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| varint single encode (`proxima-protocols/benches/quic_bench_c1_varint.rs:56` / `:68`) | v37 829 ps; v15293 1.45 ns; v494878333 1.86 ns; v151288809941952652 1.87 ns | v37 4.28 ns; v15293 5.09 ns; v494878333 4.61 ns; v151288809941952652 4.79 ns | v37 0.19; v15293 0.29; v494878333 0.40; v151288809941952652 0.39 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| varint single decode (`quic_bench_c1_varint.rs:93` / `:104`) | v37 830 ps; v15293 1.19 ns; v494878333 1.65 ns; v151288809941952652 1.5 ns | v37 1.24 ns; v15293 1.87 ns; v494878333 2.28 ns; v151288809941952652 2.07 ns | v37 0.67; v15293 0.64; v494878333 0.72; v151288809941952652 0.73 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| varint stream encode (`quic_bench_c1_varint.rs:125` / `:143`) | n16 5.59 ns; n1024 299 ns; n8192 2.337 µs; n65536 18.66 µs | n16 10.1 ns; n1024 593 ns; n8192 4.676 µs; n65536 37.45 µs | n16 0.55; n1024 0.50; n8192 0.50; n65536 0.50 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| varint stream decode (`quic_bench_c1_varint.rs:180` / `:197`) | n16 4.14 ns; n1024 243 ns; n8192 1.916 µs; n65536 15.27 µs | n16 3.82 ns; n1024 217 ns; n8192 1.7 µs; n65536 13.57 µs | n16 1.08; n1024 1.12; n8192 1.13; n65536 1.13 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| varint truncated-input reject (`quic_bench_c1_varint.rs:220` / `:226`) | 1.02 ns | 1.09 ns | 0.94 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| packet header parse, Initial (`quic_bench_c2_packet_header.rs:70` / `:76`) | 13.4 ns | 78.3 ns | 0.17 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| packet header parse, Short (`quic_bench_c2_packet_header.rs:101` / `:108`) | 1.69 ns | 59 ns | 0.03 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| packet header encode Initial and Retry round trip, proxima only (`quic_bench_c2_packet_header.rs:141,170`) | initial 18.9 ns; retry round trip 8.11 ns | no arm | n/a | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| NewReno on_sent x1000 (`quic_bench_c15_newreno.rs:118` / `:134`), group `c15_compare_on_sent_1000` (`:115`); quinn's `on_sent` is a no-op, so the arms do different work (`:130-132`) | 414 ns | 231 ns | 1.79 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| NewReno single loss event (`quic_bench_c15_newreno.rs:153` / `:169`), group `c15_compare_loss_event_single` (`:151`) | 4.58 ns | 24.6 ns | 0.19 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| NewReno send budget vs `Controller::window`: `proxima_send_budget` (`quic_bench_c15_newreno.rs:188`) / `quinn_proto_window` (`:199`), group `c15_compare_window` (`:186`); quinn's window has no in-flight tracking (`:196-197`) | 207 ps | 207 ps | 1.00 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h3 listener on warm connection under two runtimes, proxima only (`benches/h3_runtime_swap.rs:194`) | default tokio 81.59 µs; per core 43.26 µs | no arm | n/a | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| h3 tail latency by concurrency, proxima only (`benches/http/h3_tail_scaling.rs:70`; the file says "proxima-only", `:12`) | not a latency (iter_custom percentile / iters) | no arm | n/a | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | cite benches/http/h2_tail_multi_conn.rs:386-395 (same iter_custom pattern); the log prints no harness percentile lines |
| h3 tail latency by connection count, proxima only (`benches/http/h3_tail_multi_conn.rs:76`) | not a latency (iter_custom percentile / iters) | no arm | n/a | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | cite benches/http/h2_tail_multi_conn.rs:386-395 (same iter_custom pattern); the log prints no harness percentile lines |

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
`./Cargo.toml:1460-1463` (`h3_native_vs_quinn`), `:1199-1201` (`bench_h3_upstream`), `:1436-1439`
(`h3_runtime_swap`), `:1442-1445` (`h3_tail_scaling`), `:1448-1451` (`h3_tail_multi_conn`);
`proxima-protocols/Cargo.toml:584` (`quic_bench_c1_varint`), `:589`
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
| coexistence | both h3 backends compile side by side behind `http3-quinn-compat` ("selectable side-by-side", `./Cargo.toml:849-851`); `proxima-quic` keeps `quinn-compat` "until the Phase D2 cutover", `proxima-quic/Cargo.toml:28-31` | n/a |
| allocation policy | hot-path budget tracked per module, `docs/proxima-quic/alloc-budget.md`; gate "0 per alloc-budget.md", `perf-targets.md:22` | not verified here |
| interop edge | native h3 server rejects `h2load-h3` unless `--h3` is passed (nginx and curl accept it), `2026-07-01-incumbent-matrix.md:201` | n/a |
