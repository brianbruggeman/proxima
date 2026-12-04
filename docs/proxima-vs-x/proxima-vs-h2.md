# proxima vs h2

Counterpart of the `h2` crate: proxima's native HTTP/2 stack, a sans-IO frame
codec, stream/connection state machine and HPACK in `proxima-protocols`,
driven by an IO adapter in `proxima-http`. The Measured table is filled from the linux run of commit 930bb0fcb18 (i7-9700K 8 cores, Linux 7.3.5-zen1, 2026-12-03 to 2026-12-04).

## Use it

You know the `h2` crate: you give it an I/O stream, call `handshake`, then accept or open streams and drive the connection yourself. proxima splits the same work differently. A server is a `Listener` that owns the accept loop and calls a handler pipe once per request. A client is `H2ClientUpstream`, a pipe you `call`. This section does the two jobs people use `h2` for, an HTTP/2 server and an HTTP/2 client, h2's own example first and proxima's code second. Every proxima block is copied from an in-tree example, test or library file, and the citation under it gives the file and lines. `// ...` marks lines left out.

### 1. An HTTP/2 server

h2, from the crate's own `examples/server.rs`: accept a TCP connection, `handshake`, accept each stream, answer it.

```rust
    let listener = TcpListener::bind("127.0.0.1:5928").await?;

    println!("listening on {:?}", listener.local_addr());

    loop {
        if let Ok((socket, _peer_addr)) = listener.accept().await {
            tokio::spawn(async move {
                if let Err(e) = serve(socket).await {
                    println!("  -> err={:?}", e);
                }
            });
        }
    }
// ...
async fn serve(socket: TcpStream) -> Result<(), Box<dyn Error + Send + Sync>> {
    let mut connection = server::handshake(socket).await?;
    println!("H2 connection bound");

    while let Some(result) = connection.accept().await {
        let (request, respond) = result?;
        tokio::spawn(async move {
            if let Err(e) = handle_request(request, respond).await {
                println!("error while handling request: {}", e);
            }
        });
    }

    println!("~~~~~~~~~~~ H2 connection CLOSE !!!!!! ~~~~~~~~~~~");
    Ok(())
}
// ...
    let response = http::Response::new(());
    let mut send = respond.send_response(response, false)?;
    println!(">>>> send");
    send.send_data(Bytes::from_static(b"hello "), false)?;
    send.send_data(Bytes::from_static(b"world\n"), true)?;

    Ok(())
}
```

Source: h2 `TcpListener` (`h2-0.4.15/examples/server.rs:13-65`).

proxima: the handler is an ordinary pipe, the same one every proxima listener takes. `.h2()` selects the native, tokio-free h2c listener, and `.serve()` returns once it is listening:

```rust
struct ConstantOk;

impl SendPipe for ConstantOk {
    type In = Request<Bytes>;
    type Out = Response<Bytes>;
    type Err = ProximaError;

    fn call(
        &self,
        _request: Request<Bytes>,
    ) -> impl Future<Output = Result<Response<Bytes>, ProximaError>> + Send {
        async move { Ok(Response::new(200).with_body(Bytes::from_static(b"ok"))) }
    }
}
// ...
    let server = Listener::builder()
        .bind(bind)
        .h2()
        .handle(into_handle(ConstantOk))
        .serve()
        .await?;
```

Source: `ConstantOk` (`examples/h2_native_server.rs:33-78`). Run: `cargo run --example h2_native_server` (`examples/h2_native_server.rs:9`); its manifest entry needs features `http2` and `http-prime-deps` (`./Cargo.toml:1895-1898`), both in `default` (`./Cargo.toml:533-555`). `cargo tree --example h2_native_server -e normal -i tokio` is empty (`examples/h2_native_server.rs:12`).

That is h2 *prior knowledge* over cleartext (h2c). To take h1 and h2 on one port and let proxima sniff each connection, use `.any()`; to refuse everything but h2 on a port, use `.accept("h2")`:

```rust
    let any_bind = free_loopback_addr()?;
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

Source: `Listener::builder` (`examples/any_listener.rs:122-154`). Run: `cargo run --example any_listener --features http1-native` (`examples/any_listener.rs:25`). On the pinned port an h1 client gets no response at all (`examples/any_listener.rs:160-168`).

For h2 over TLS, `.tls(TlsConfig)` decorates the same chain (`Listener::builder`, `examples/sugar_composition.rs:89-95`; feature `tls`, `./Cargo.toml:630`). That example proves the listener comes up; it does not make an h2 TLS request. The example points at `tests/e2e/listener_client_interop.rs` for the handshake proof (`examples/sugar_composition.rs:101-103`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima_native` (`benches/http/h2_native_vs_h2_crate_e2e.rs:281`) / `h2_crate` (`benches/http/h2_native_vs_h2_crate_e2e.rs:272`), `best_case_get_minimal`; the incumbent arm is a bench-only listener on the `h2` crate, driven by the same h2-crate client (`benches/common/h2_external.rs:1-9`) | one minimal GET, warm h2 client, loopback | 40.53 µs | 55.52 µs | 0.73 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `proxima_native` (`benches/http/h2_native_vs_h2_crate_e2e.rs:309`) / `h2_crate` (`benches/http/h2_native_vs_h2_crate_e2e.rs:300`), `balanced_browser_get`; the incumbent arm is a bench-only listener on the `h2` crate, driven by the same h2-crate client (`benches/common/h2_external.rs:1-9`) | one browser-like GET with a header set, warm h2 client | 36.11 µs | 36 µs | 1.00 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `proxima_native` (`benches/http/h2_native_vs_h2_crate_e2e.rs:341`) / `h2_crate` (`benches/http/h2_native_vs_h2_crate_e2e.rs:330`), `worst_case_post_echo_32kib`; the incumbent arm is a bench-only listener on the `h2` crate, driven by the same h2-crate client (`benches/common/h2_external.rs:1-9`) | one POST with a 32 KiB body echoed back | 48.81 µs | 43.15 µs | 1.13 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `proxima_native` (`benches/http/h2_native_vs_h2_crate_tail.rs:234`) / `h2_crate` (`benches/http/h2_native_vs_h2_crate_tail.rs:233`), concurrency 1, p50; the incumbent arm is a bench-only listener on the `h2` crate, driven by the same h2-crate client (`benches/common/h2_external.rs:1-9`) | one minimal h2 GET, warm client, client-observed latency | 12.18 us | 22.78 us | 0.53 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 240904 / 120305, 3 s window |
| `proxima_native` (`benches/http/h2_native_vs_h2_crate_tail.rs:234`) / `h2_crate` (`benches/http/h2_native_vs_h2_crate_tail.rs:233`), concurrency 1, p99; the incumbent arm is a bench-only listener on the `h2` crate, driven by the same h2-crate client (`benches/common/h2_external.rs:1-9`) | one minimal h2 GET, warm client, client-observed latency | 15.81 us | 50.69 us | 0.31 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 240904 / 120305, 3 s window |
| `proxima_native` (`benches/http/h2_native_vs_h2_crate_tail.rs:234`) / `h2_crate` (`benches/http/h2_native_vs_h2_crate_tail.rs:233`), concurrency 10, p50; the incumbent arm is a bench-only listener on the `h2` crate, driven by the same h2-crate client (`benches/common/h2_external.rs:1-9`) | one minimal h2 GET, warm client, client-observed latency | 54.91 us | 50.75 us | 1.08 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 535334 / 623207, 3 s window |
| `proxima_native` (`benches/http/h2_native_vs_h2_crate_tail.rs:234`) / `h2_crate` (`benches/http/h2_native_vs_h2_crate_tail.rs:233`), concurrency 10, p99; the incumbent arm is a bench-only listener on the `h2` crate, driven by the same h2-crate client (`benches/common/h2_external.rs:1-9`) | one minimal h2 GET, warm client, client-observed latency | 101.31 us | 64.89 us | 1.56 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 535334 / 623207, 3 s window |
| `proxima_native` (`benches/http/h2_native_vs_h2_crate_tail.rs:234`) / `h2_crate` (`benches/http/h2_native_vs_h2_crate_tail.rs:233`), concurrency 100, p50; the incumbent arm is a bench-only listener on the `h2` crate, driven by the same h2-crate client (`benches/common/h2_external.rs:1-9`) | one minimal h2 GET, warm client, client-observed latency | 453.89 us | 456.45 us | 0.99 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 659750 / 655528, 3 s window |
| `proxima_native` (`benches/http/h2_native_vs_h2_crate_tail.rs:234`) / `h2_crate` (`benches/http/h2_native_vs_h2_crate_tail.rs:233`), concurrency 100, p99; the incumbent arm is a bench-only listener on the `h2` crate, driven by the same h2-crate client (`benches/common/h2_external.rs:1-9`) | one minimal h2 GET, warm client, client-observed latency | 748.54 us | 524.80 us | 1.43 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 659750 / 655528, 3 s window |
| `proxima_native` (`benches/http/h2_native_vs_h2_crate_alloc.rs:275`) / `proxima_h2_crate` (`benches/http/h2_native_vs_h2_crate_alloc.rs:274`), bytes/req; the incumbent arm is a bench-only listener on the `h2` crate, driven by the same h2-crate client (`benches/common/h2_external.rs:1-9`) | one minimal GET, warm client, counting global allocator over a 3 s window | 4432 | 1677 | 2.64 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | one 3 s window |
| `proxima_native` (`benches/http/h2_native_vs_h2_crate_alloc.rs:275`) / `proxima_h2_crate` (`benches/http/h2_native_vs_h2_crate_alloc.rs:274`), allocs/req; the incumbent arm is a bench-only listener on the `h2` crate, driven by the same h2-crate client (`benches/common/h2_external.rs:1-9`) | one minimal GET, warm client, counting global allocator over a 3 s window | 18.0 | 15.0 | 1.20 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | one 3 s window |
| `h2_frame_header_parse/proxima_native` (`benches/http/h2_native_vs_h2_crate.rs:47`) / `h2_frame_header_parse/h2_crate` (`benches/http/h2_native_vs_h2_crate.rs:54`); bare h2 crate frame code | frame header parse, no socket | 1.65 ns | 1.09 ns | 1.51 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `h2_frame_data_parse/proxima_native/64b` (`benches/http/h2_native_vs_h2_crate.rs:121`) / `h2_frame_data_parse/h2_crate/64b` (`benches/http/h2_native_vs_h2_crate.rs:139`); bare h2 crate frame code | DATA frame parse, 64 B payload, no socket | 25.8 ns | 11.2 ns | 2.31 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `h2_frame_ping_parse/proxima_native` (`benches/http/h2_native_vs_h2_crate.rs:169`) / `h2_frame_ping_parse/h2_crate` (`benches/http/h2_native_vs_h2_crate.rs:184`); bare h2 crate frame code | PING frame parse, no socket | 8.21 ns | 2.17 ns | 3.78 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `h2_frame_settings_parse/proxima_native/16_entries` (`benches/http/h2_native_vs_h2_crate.rs:228`) / `h2_frame_settings_parse/h2_crate/16_entries` (`benches/http/h2_native_vs_h2_crate.rs:243`); bare h2 crate frame code | SETTINGS frame parse, 16 entries, no socket | 98.2 ns | 40.8 ns | 2.41 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `h2_frame_settings_encode/proxima_native` (`benches/http/h2_native_vs_h2_crate.rs:344`) / `h2_frame_settings_encode/h2_crate` (`benches/http/h2_native_vs_h2_crate.rs:369`); bare h2 crate frame code | SETTINGS frame encode, no socket | 10.6 ns | 17 ns | 0.62 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |

These rows time the server path the job's handler sits under: a request in, a response out, and the frame codec beneath it. They do not time `Listener::builder`, `.any()` or TLS. HPACK and the remaining frame rows are in the Measured table.

### 2. An HTTP/2 client

h2, from the crate's own `examples/client.rs`: connect, `handshake`, send the request, drive the connection on a task, read the response.

```rust
    let tcp = TcpStream::connect("127.0.0.1:5928").await?;
    let (mut client, h2) = client::handshake(tcp).await?;
// ...
    let request = Request::builder()
        .uri("https://http2.akamai.com/")
        .body(())
        .unwrap();
// ...
    let (response, mut stream) = client.send_request(request, false).unwrap();
// ...
    // Spawn a task to run the conn...
    tokio::spawn(async move {
        if let Err(e) = h2.await {
            println!("GOT ERR={:?}", e);
        }
    });

    let response = response.await?;
    println!("GOT RESPONSE: {:?}", response);
```

Source: h2 `client::handshake` (`h2-0.4.15/examples/client.rs:12-38`).

proxima: `H2ClientUpstream::new(transport, authority, secure, label)` takes the TCP transport, the `:authority` value, whether the scheme is `https`, and a label for tracing. The example spawns no connection task, and the client connects when you first call it (`StreamUpstream`, `proxima-http/src/http2/client.rs:104-105`). The loop around `call` in this example is defensive, as its own comment says (`examples/h2_native_server.rs:80-82`):

```rust
    let client = H2ClientUpstream::new(
        PrimeTcpUpstream::new(bind),
        format!("{bind}"),
        false,
        "h2-native-example",
    );
    let mut attempts_left = 100;
    let response = loop {
        match client.call(constant_ok_request()?).await {
            Ok(response) => break response,
            Err(error) if attempts_left > 0 => {
                attempts_left -= 1;
                sleep(Duration::from_millis(20)).await;
                let _ = error;
            }
            Err(error) => return Err(error),
        }
    };
```

Source: `H2ClientUpstream` (`examples/h2_native_server.rs:83-100`). Run: `cargo run --example h2_native_server`. The request is a `Request<Bytes>` built with `Request::builder().method("POST").path("/").body(..).build()` (`Request::builder`, `examples/h2_native_server.rs:61-67`), and the answer is a `Response<Bytes>` with `status` and `payload` (`examples/h2_native_server.rs:102-107`). `H2ClientUpstream::new` and its meaning are at `proxima-http/src/http2/client.rs:127-136`.

Microbench: group `h2_client_get` (`benches/http/h2_client_jobs.rs:151`), three ids, all against one in-process h2 server and parity-checked before timing (`benches/http/h2_client_jobs.rs:145-149`):

- `h2_crate_warm_connection` (`benches/http/h2_client_jobs.rs:154`): the `h2` crate client on one handshaken connection, which is its design point.
- `proxima_H2ClientUpstream_connect_per_call` (`benches/http/h2_client_jobs.rs:158`): `H2ClientUpstream::call`, which connects and handshakes on every call. proxima has no warm-connection counterpart.
- `h2_crate_connect_per_call` (`benches/http/h2_client_jobs.rs:163`): the `h2` crate handshaken per request, the like-for-like scope of the proxima arm.

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `h2_client_get/proxima_H2ClientUpstream_connect_per_call` (`benches/http/h2_client_jobs.rs:158`) / `h2_client_get/h2_crate_connect_per_call` (`benches/http/h2_client_jobs.rs:163`); both arms connect and handshake on every call | one GET against an in-process h2 server, a new connection and handshake per call | 82.595 µs | 72.977 µs | 1.13 (lower is better); proxima is slower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run, 5 s measurement time (`benches/http/h2_client_jobs.rs:152`) |
| `h2_client_get/proxima_H2ClientUpstream_connect_per_call` (`benches/http/h2_client_jobs.rs:158`) / `h2_client_get/h2_crate_warm_connection` (`benches/http/h2_client_jobs.rs:154`); the incumbent arm reuses one handshaken connection, proxima has no such mode | one GET against an in-process h2 server, proxima connecting per call against the `h2` crate on a warm connection | 82.595 µs | 29.110 µs | 2.84 (lower is better); proxima is slower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run, 5 s measurement time (`benches/http/h2_client_jobs.rs:152`) |

Values are criterion's middle estimate (run of 2026-12-04, i7-9700K 8 cores, Linux 7.3.5-zen1, commit 75a16b1baea). The ranges around them were 74.607 to 91.184 µs for the proxima arm, 72.759 to 73.203 µs for `h2_crate_connect_per_call` and 24.823 to 35.010 µs for the warm arm. The warm arm and the proxima arm both vary widely inside this one run; the like-for-like arm is the narrow one. Run: `cargo bench --bench h2_client_jobs --features http2,tokio` (`[[bench]] name = "h2_client_jobs"`, `./Cargo.toml:2255`).

### What proxima adds and lacks for these jobs

Lacks, in the order it hurts:

- **A new connection on every call.** `H2ClientUpstream` dials and handshakes per call: `drive_unary` runs `upstream.connect()` and then `Connection::new_client(..)` inside each call (`proxima-http/src/http2/client.rs:196-205`). The module doc calls connection reuse and stream multiplexing "a later layer" (`proxima-http/src/http2/client.rs:25-28`). h2 handshakes once and multiplexes streams on that connection (`h2-0.4.15/examples/client.rs:12-38`).
- **No h2-level control from the handler.** h2 gives you the stream: per-chunk `data()`, `release_capacity` flow control (`release_capacity`, `h2-0.4.15/examples/server.rs:55`), `send_response` with an end-of-stream flag (`send_response`, `h2-0.4.15/examples/server.rs:59`), and trailers both ways (`send_trailers`, `h2-0.4.15/examples/client.rs:28`; `trailers`, `h2-0.4.15/examples/client.rs:47`). A proxima handler gets a `Request<Bytes>` with a buffered `payload` and an optional `stream` (`Request`, `proxima-primitives/src/pipe/request.rs:265-282`) and returns a `Response<Bytes>`. No example shows a handler sending trailers or managing flow control: `grep -rlE 'send_trailers|release_capacity|send_reset|\.trailers\(' examples` finds nothing.
- **No h2 client builder.** `H2ClientUpstream` has "no `H2ClientConfig`, no builder, and no `from_config`"; its settings cannot come from a file or the environment (`proxima-http/src/http2/client.rs:115-118`). h2 has `client::Builder` (`Builder`, `h2-0.4.15/src/client.rs:309`) with its own `handshake` (`handshake`, `h2-0.4.15/src/client.rs:1220`).
- **No `h2()` on the universal `Client` builder.** `ClientProtocolExt` offers `http` (`http`, `src/client/protocol.rs:33`) through `pgwire` (`pgwire`, `src/client/protocol.rs:178`), and no `h2`. An h2 client is `H2ClientUpstream` by hand. Which wire `Client::http(url)` chooses, no example read here says.
- **No example of a TLS h2 request.** The missing example: an `https` request through `H2ClientUpstream` or `Client` against a `.tls(..)` listener.

Adds:

- **The server is one builder chain with the other wires.** The same handler serves h2c (`.h2()`), h1 and h2 together (`.any()`), TLS (`.tls(..)`) and h3 (`.quic()`; see [proxima-vs-h3-quinn.md](proxima-vs-h3-quinn.md)).
- **No tokio.** `h2` requires tokio with `io-util` (`h2-0.4.15/Cargo.toml:102-104`). The example uses the native client over `PrimeTcpUpstream` with no tokio in the request path (`PrimeTcpUpstream`, `examples/h2_native_server.rs:5-6`).
- **Admission.** A spec key caps in-flight requests and the listener sheds the rest with a real 503: `.spec("max_in_flight_requests", json!(1))` (`max_in_flight_requests`, `examples/any_listener_client_resilience.rs:173`).
- **Cargo features.** Root feature `http2` is `proxima-http/http2-native` (`./Cargo.toml:621`); it is in `default` (`"http2", "http3"`, `./Cargo.toml:546`). `proxima-http`'s `http2-native` is the tokio-free base and its `http2` adds tokio (`http2-native`, `proxima-http/Cargo.toml:163-169`).


## Answer table

Incumbent version: h2 0.4.15 (`./Cargo.lock:2056-2057`; registry copy
`<cargo registry src>/*/h2-0.4.15/`). The workspace requirement is `0.4.14`
(`./Cargo.toml:169`).

| question | proxima | h2 0.4.15 |
|---|---|---|
| is proxima faster end to end | no current number. The e2e and tail benches exist (Measured). Their "h2 crate" arm is a bench-only listener on the h2 crate driven by the same h2-crate client, not the bare crate, `benches/common/h2_external.rs:1-9`, `benches/http/h2_native_vs_h2_crate_e2e.rs:12-15` | n/a |
| memory per request | no current number. `h2_native_vs_h2_crate_alloc` counts bytes and allocations per request for `proxima_native`, `proxima_h2_crate` and `hyper_http2`, `h2_native_vs_h2_crate_alloc.rs:274-276`. `docs/proxima-h2/alloc-budget.md:36,42` names the one per-request `Vec<(Bytes,Bytes)>` proxima still allocates | n/a |
| HPACK Huffman | no current number. `hpack_huffman` times encode and decode against a vendored h2 copy, `proxima-protocols/benches/hpack_huffman.rs:56,69,97,109` | private `hpack` module, not importable, `h2-0.4.15/src/lib.rs:111` |
| what it is | sans-IO codec: frame parse/encode, stream FSM, connection FSM, HPACK, `proxima-protocols/src/http2_codec/mod.rs:1-13` | HTTP/2 client and server over tokio IO, `h2-0.4.15/src/lib.rs` (`pub mod client`, `:127`) |
| runtime coupling | none in the codec. The std IO adapter is `proxima-http::http2` and keeps tokio at its edge, `http2_codec/mod.rs:34-36` | requires `tokio` with `io-util`, `h2-0.4.15/Cargo.toml:102-104` |
| `no_std` | `--no-default-features --features http2_codec` is tier-3 (stream FSM only); `http2_codec-alloc` adds frame, stream table, connection, `proxima-protocols/src/http2_codec/mod.rs:18-26`; features at `proxima-protocols/Cargo.toml:257-263` | not offered, upstream docs, not verified here beyond the tokio dependency above |
| connection FSM | `Connection::feed(&mut self, bytes)`, `http2_codec/connection.rs:250,507` | internal `proto` module, public only under `unstable`, `h2-0.4.15/src/lib.rs:116-118` |
| frame layer public | `FrameHeader::parse` `proxima-protocols/src/http2_codec/frame.rs:112`, `parse_payload` `:460`, `encode_frame` `:606`, `encode_frame_vectored` `:662` | `frame` is `pub` only with feature `unstable`, `h2-0.4.15/src/lib.rs:123-125`; `Head::parse` `h2-0.4.15/src/frame/head.rs:40`. HPACK stays private (`mod hpack`, `h2-0.4.15/src/lib.rs:111`) |
| HPACK | `proxima-protocols/src/hpack/{encoder,decoder,dynamic_table,huffman,integer,static_table}.rs` | private `hpack` module, not importable |
| hpack bench incumbent | compares against a vendored copy of the h2-0.4.14 Huffman table, not the live crate, `proxima-protocols/benches/hpack_huffman.rs:16-19` | n/a |
| encode output | `encode_frame_vectored` returns segments so DATA payload is not copied (bench group `h2_frame_data_encode`, `benches/http/h2_native_vs_h2_crate.rs:259-313`) | h2 builds frames into its codec buffer, upstream docs, not verified here |

## What in proxima uses the h2 crate

Nothing in a library path. The root crate declares it optional with
`features = ["unstable"]` (`./Cargo.toml:380`). It is enabled only by the
`tokio` feature (`./Cargo.toml:718,726`), and the comment there says it is "only
used by benches/e2e tests comparing proxima's native h2 driver against it
(never by proxima's own code)" (`./Cargo.toml:722-725`). The client call sites
are `benches/http/h2_native_vs_h2_crate_e2e.rs:196-252`; the server on the h2
crate is a bench-only listener, `benches/common/h2_external.rs:46,77`
(its header says "bench-comparison code, not production code", `:8-9`). The
frame benches call the h2 crate's `frame` module
(`h2_native_vs_h2_crate.rs:13-15`). `grep 'h2::'` over `src/` finds no call
(only `src/settings/tuning.rs:11`, a doc comment).

## Measured

No number on this page comes from an old run. Every cell is filled from the linux run.
The commands under Run it produced them; each row carries
the date, machine, commit and run count of that run. Ratio is proxima over
incumbent. Lower is better in every time and bytes row. Each arm cite is the
`file:line` of the proxima arm and the incumbent arm.

What the "h2 crate" arm is. The frame and HPACK rows time bare crate code
(the HPACK incumbent is a vendored copy, `hpack_huffman.rs:16-19`). The e2e,
tail and alloc rows compare proxima's native listener against a bench-only
listener on the h2 crate (`benches/common/h2_external.rs`), with the same h2
crate client driving both.

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| frame header parse (`h2_native_vs_h2_crate.rs:47` / `:54`) | 1.65 ns | 1.09 ns | 1.51 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| frame header encode (`benches/http/h2_native_vs_h2_crate.rs:83` / `:92`) | 2.69 ns | 2.49 ns | 1.08 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| DATA parse, per payload size (`benches/http/h2_native_vs_h2_crate.rs:121` / `:139`) | 64b 25.8 ns; 4kib 25.8 ns; 64kib 25.8 ns | 64b 11.2 ns; 4kib 11.2 ns; 64kib 11.2 ns | 64b 2.31; 4kib 2.31; 64kib 2.31 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| PING parse (`benches/http/h2_native_vs_h2_crate.rs:169` / `:184`) | 8.21 ns | 2.17 ns | 3.78 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| SETTINGS parse, per entry count (`benches/http/h2_native_vs_h2_crate.rs:228` / `:243`) | 1_entries 14 ns; 6_entries 17.1 ns; 16_entries 98.2 ns | 1_entries 7.03 ns; 6_entries 21.9 ns; 16_entries 40.8 ns | 1_entries 1.99; 6_entries 0.78; 16_entries 2.41 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| DATA encode, contiguous and vectored vs `h2_crate_head_only`: `proxima_native_contiguous` (`benches/http/h2_native_vs_h2_crate.rs:269`), `proxima_native_vectored` (`:286`) / `h2_crate_head_only` (`:313`; the h2 arm encodes the header only) | contiguous_64b 5.63 ns; contiguous_4kib 36.3 ns; contiguous_64kib 1.221 µs; vectored_64b 35 ns; vectored_4kib 34.4 ns; vectored_64kib 34.9 ns | contiguous_64b 14.6 ns; contiguous_4kib 14.6 ns; contiguous_64kib 14.6 ns; vectored_64b 14.6 ns; vectored_4kib 14.6 ns; vectored_64kib 14.6 ns | contiguous_64b 0.39; contiguous_4kib 2.48; contiguous_64kib 83.62; vectored_64b 2.40; vectored_4kib 2.36; vectored_64kib 2.39 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| SETTINGS encode (`benches/http/h2_native_vs_h2_crate.rs:344` / `:369`) | 10.6 ns | 17 ns | 0.62 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| e2e `best_case_get_minimal`: `proxima_native` (`benches/http/h2_native_vs_h2_crate_e2e.rs:281`) / `h2_crate` (`:272`) | 40.53 µs | 55.52 µs | 0.73 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| e2e `balanced_browser_get`: `proxima_native` (`benches/http/h2_native_vs_h2_crate_e2e.rs:309`) / `h2_crate` (`:300`) | 36.11 µs | 36 µs | 1.00 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| e2e `worst_case_post_echo_32kib`: `proxima_native` (`benches/http/h2_native_vs_h2_crate_e2e.rs:341`) / `h2_crate` (`:330`) | 48.81 µs | 43.15 µs | 1.13 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| tail p50 and p99 at concurrency 1, 10, 100 (`h2_native_vs_h2_crate_tail.rs:234` / `:230`) | c1 p50 12.18 us; c1 p99 15.81 us; c10 p50 54.91 us; c10 p99 101.31 us; c100 p50 453.89 us; c100 p99 748.54 us | c1 p50 22.78 us; c1 p99 50.69 us; c10 p50 50.75 us; c10 p99 64.89 us; c100 p50 456.45 us; c100 p99 524.80 us | c1 p50 0.53; c1 p99 0.31; c10 p50 1.08; c10 p99 1.56; c100 p50 0.99; c100 p99 1.43 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count at c1 240904 / 120305, 3 s window per concurrency |
| alloc bytes per request (`h2_native_vs_h2_crate_alloc.rs:275` / `:274`) | 4432 | 1677 | 2.64 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | one 3 s window |
| alloc allocations per request (`benches/http/h2_native_vs_h2_crate_alloc.rs:275` / `:274`) | 18.0 | 15.0 | 1.20 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | one 3 s window |
| HPACK Huffman encode, per payload (`proxima-protocols/benches/hpack_huffman.rs:56` / `:69`) | www_example_com 33.3 ns; no_cache 17.5 ns; custom_value 25.7 ns; user_agent_chrome 244 ns; cookie_512b 962 ns; body_chunk_4kib 8.493 µs | www_example_com 25.3 ns; no_cache 13.5 ns; custom_value 19.9 ns; user_agent_chrome 184 ns; cookie_512b 727 ns; body_chunk_4kib 6.353 µs | www_example_com 1.32; no_cache 1.29; custom_value 1.29; user_agent_chrome 1.32; cookie_512b 1.32; body_chunk_4kib 1.34 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| HPACK Huffman decode, per payload (`hpack_huffman.rs:97` / `:109`) | www_example_com 31 ns; no_cache 16.6 ns; custom_value 22.2 ns; user_agent_chrome 241 ns; cookie_512b 896 ns; body_chunk_4kib 7.657 µs | www_example_com 49.6 ns; no_cache 28.8 ns; custom_value 38.9 ns; user_agent_chrome 370 ns; cookie_512b 1.334 µs; body_chunk_4kib 12.75 µs | www_example_com 0.63; no_cache 0.58; custom_value 0.57; user_agent_chrome 0.65; cookie_512b 0.67; body_chunk_4kib 0.60 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `h2_native_frame` parse and encode, proxima only (`benches/http/h2_native_frame.rs:50,56,80,117,148,190`) | header/parse 623 ps; header/encode 2.7 ns; parse_data/64b 25.6 ns; parse_data/4kib 25.6 ns; parse_data/64kib 25.7 ns; parse_headers/no_priority 26 ns; parse_headers/with_priority 27 ns; parse_settings/1_entries 11.4 ns; parse_settings/6_entries 12.9 ns; parse_settings/16_entries 101 ns; parse_lifecycle/ping 8.25 ns; parse_lifecycle/rst_stream 8.16 ns; parse_lifecycle/window_update 8.16 ns; parse_lifecycle/goaway_empty_debug 10.4 ns; encode_data/64b 6.71 ns; encode_data/4kib 36 ns; encode_data/64kib 1.22 µs; encode_data_vectored/64b 34.6 ns; encode_data_vectored/4kib 34.9 ns; encode_data_vectored/64kib 34.8 ns | no arm | n/a | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |

The alloc bench also has a `hyper_http2` arm (`h2_native_vs_h2_crate_alloc.rs:276`)
that is not an h2 crate comparison. The command for each row is under Run it.


## Run it

```
cd <repo root>
cargo bench --bench h2_native_vs_h2_crate        --features http2,tokio
cargo bench --bench h2_native_vs_h2_crate_e2e    --features http2,tokio,http1
cargo bench --bench h2_native_vs_h2_crate_tail   --features http2,tokio,http1
cargo bench --bench h2_native_vs_h2_crate_alloc  --features http2,tokio,http-hyper
cargo bench --bench h2_native_frame              --features http2,tokio
cargo bench -p proxima-protocols --bench hpack_huffman --features hpack
```

Features are the `required-features` lines in `Cargo.toml`:
`h2_native_frame` `./Cargo.toml:1364-1367`, `h2_native_vs_h2_crate` `:1370-1373`, `h2_native_vs_h2_crate_e2e` `:1376-1379`,
`h2_native_vs_h2_crate_tail` `:1382-1385`, `h2_native_vs_h2_crate_alloc` `:1388-1391`; and `proxima-protocols/Cargo.toml:485`
(`hpack_huffman`). `tail` and `alloc` are not criterion benches; they print
their own tables (`h2_native_vs_h2_crate_tail.rs:21-23`,
`h2_native_vs_h2_crate_alloc.rs:12-16`). Not run in this pass.

## Gaps

| missing comparison | artifact that closes it |
|---|---|
| HPACK against the live h2 crate | h2 keeps `hpack` private; the vendored copy (`hpack_huffman.rs:16-19`) can drift from 0.4.15. A bench pinned to the lock version, or a diff check on the vendored table |

## Where the designs differ

| aspect | proxima | h2 crate |
|---|---|---|
| layering | frame, stream, connection are separate sans-IO layers; IO adapter sits outside, `http2_codec/mod.rs:6-13,34` | codec, proto and client/server in one tokio-coupled crate |
| DATA encode | vectored segments, payload `Bytes` shared by refcount, `proxima-protocols/src/http2_codec/frame.rs:662`; bench note at `h2_native_vs_h2_crate.rs:19-22` | not verified here |
| compared scope in DATA encode | the h2 arm is labelled `h2_crate_head_only` (`h2_native_vs_h2_crate.rs:313`), so it encodes the header only | n/a |
| header events | owned `Vec<(Bytes,Bytes)>` per request, recycled per connection, `docs/proxima-h2/alloc-budget.md:36,42` | not verified here |
| feature tiers | `http2_codec` / `-alloc` split, `proxima-protocols/Cargo.toml:257-263` | no |
