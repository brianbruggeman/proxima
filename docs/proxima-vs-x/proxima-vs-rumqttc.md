# proxima vs rumqttc

Counterpart: `proxima-mqtt`, an MQTT v3.1.1 facade over the sans-IO codec in `proxima_protocols::mqtt`: an async client pipe (`MqttClientUpstream`) driving a sans-IO `ClientSession`, and a listener-side pub/sub broker (`MqttBroker`, mounted as `MqttAnyProtocol`) (`proxima-mqtt/src/lib.rs:1-23`). Incumbent: rumqttc. No copy of rumqttc is in `<cargo registry src>/*/`, `Cargo.lock` or any `Cargo.toml` (`grep -rniE 'rdkafka|lapin|rumqtt|hickory-(resolver|client|server|net)|trust-dns' --include=Cargo.toml --include=Cargo.lock .`, excluding `.wt/`, `target/`, `.claude/`, matches nothing, run 2026-12-03). Every rumqttc fact is "upstream docs, not verified here".

Status: partial. The bench compares parsers, not clients. Its incumbent crate arm is `mqttbytes` 0.6.0 (`./Cargo.lock:3077-3078`, a dev-dependency at `proxima-protocols/Cargo.toml:370`, pin `./Cargo.toml:194`). Its registry manifest says "MQTT 4/5 serialization and deserialization" and names the repository `github.com/bytebeamio/rumqtt` (`mqttbytes-0.6.0/Cargo.toml:17,22`). Whether rumqttc embeds this crate is upstream docs, not verified here. `proxima-protocols/src/mqtt/mod.rs:16` names `rumqttd` and `ntex-mqtt` as reference crates; the bench uses neither.

The functional gap is larger than any parser delta: proxima-mqtt is v3.1.1 only, has no will, no retained storage, no QoS 2 publish from its client, and its broker delivers every message at QoS 0.

## Use it

Four jobs people use an MQTT crate for: put a broker on a port, connect a client, publish, and subscribe. Each job shows proxima's universal front door first (the `Client` or the `Listener`), then the protocol crate's own API, then a Run line and what proxima adds or lacks. Publish and subscribe have no compiled source through the universal `Client`; they are named gaps below, with the grep that proves it.

How to read the blocks. Proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation and `///` doc-comment markers are stripped and `// ...` marks lines left out, nothing else is changed. No cargo ran for this page, so none of the commands below was run here; each is the command the file documents, or the `required-features` of its manifest entry.

No rumqttc code appears on this page. rumqttc is not in `./Cargo.lock` and no `rumqttc-*` directory is in the cargo registry copy (`grep -n -E '^name = "rumqttc"$' Cargo.lock` returned no line and `ls` of the registry source directory matched no `rumqtt*` name, run 2026-12-03), so there is no locked copy to quote from, and a snippet written from memory is a claim nothing here can check. The incumbent side of every job below is "upstream docs, not verified here".

### The two front doors

proxima has one client and one listener for every protocol. `Client::builder` (`src/client/handle.rs:188`) starts a client, and a method from `ClientProtocolExt` (`src/client/protocol.rs:25`) names the protocol and the dial target as a DSN, a connection string such as `mqtt://[user:pass@]broker[:port]`. `.mqtt(dsn)` is the one used here. `build()` is lazy, so no socket opens until the first `send()` (`src/client/protocol.rs:22-23`). `Client::call` (`src/client/handle.rs:209`) takes a verb and a path and returns a request builder; `send()` runs it.

The listener side is `Listener::builder()`. `.mqtt(handler)` is the typed sugar (`mqtt`, `src/listener/protocol.rs:366`); the open form is `.any()` (`src/listener/handle.rs:232`), which accepts every registered protocol on one port, and `.accept(name)` (`src/listener/handle.rs:252`), which accepts exactly one. The builder still wants an HTTP `.handle(pipe)`, as the example below shows.

`App` (`src/app.rs:31`) is the HTTP application type that [proxima-vs-axum.md](proxima-vs-axum.md) compares to axum's `Router`. It has no MQTT method: `grep -n -i -E 'mqtt' src/app.rs` returns no line (run 2026-12-03). An MQTT broker is mounted on a `Listener`, not on an `App`.

### Serve a broker

rumqttc is a client library (upstream docs, not verified here; the in-tree codec names `rumqttd` as the broker reference, `proxima-protocols/src/mqtt/mod.rs:16`), so there is no rumqttc side of this job. proxima can be the broker. A handler is a `SendPipe`, proxima's one async step type: a request type `In` goes in and `Result<Out, Err>` comes out. For MQTT `In` is `MqttPipeRequest` and `Out` is `MqttPipeReply`. This one answers every `CONNECT` with an accepting `CONNACK`:

```rust
struct AllowAll;

impl SendPipe for AllowAll {
    type In = MqttPipeRequest;
    type Out = MqttPipeReply;
    type Err = ProximaError;

    async fn call(&self, _request: MqttPipeRequest) -> Result<MqttPipeReply, ProximaError> {
        Ok(Response::typed(
            200,
            MqttReply::ConnAck {
                session_present: false,
                return_code: 0,
            },
        ))
    }
}
```

Source: `AllowAll` (`examples/protocol_fleet.rs:275-291`), a struct declared inside `mqtt_section` (`examples/protocol_fleet.rs:271`). Mounting it on the universal listener:

```rust
let bind = free_loopback_addr()?;
let server = Listener::builder()
    .bind(bind)
    .tcp()
    .handle(into_handle(NullHttp))
    .mqtt(into_mqtt_handle(AllowAll))
    .serve()
    .await?;
```

Source: `Listener` (`examples/protocol_fleet.rs:293-300`); `NullHttp` and `free_loopback_addr` are helpers in the same file (`examples/protocol_fleet.rs:28-48`). Run: `cargo run -p proxima-lib --example protocol_fleet --features http1-native,memcached-listener,memcached-client,dns-listener,dns-client,kafka-listener,kafka-client,mqtt-listener,mqtt-client,amqp-listener,amqp-client,sync-wrappers`. That is the `required-features` list of the manifest entry (`./Cargo.toml:1963-1971`). The file's own header run line (`examples/protocol_fleet.rs:16-17`) leaves out `sync-wrappers` (`./Cargo.toml:1970`), and no other feature in that list implies it (`grep -n 'sync-wrappers' Cargo.toml` returns only the definition at `:580`, the entry at `:1957` and other entries' `required-features`). The example runs all five protocols in turn and exits on the first failure.

The protocol crate's own API sits one level down: the per-connection driver and the broker, with no `Listener` and no registry. `spawn_server` accepts TCP connections and hands each to `serve_connection`, sharing one `MqttBroker`:

```rust
async fn spawn_server(handler_pipe: AllowAllExcept) -> std::net::SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let bind_addr = listener.local_addr().expect("local_addr");
    let handler = proxima_mqtt::into_mqtt_handle(handler_pipe);
    let broker = Arc::new(MqttBroker::new());
    let config = Arc::new(MqttServerConfig::default());
    tokio::spawn(async move {
        loop {
            let Ok((stream, _peer)) = listener.accept().await else {
                return;
            };
            let connection = TokioTcpConnection::from_tokio(stream);
            let handler = handler.clone();
            let broker = Arc::clone(&broker);
            let config = Arc::clone(&config);
            tokio::spawn(async move {
                let (_shutdown_tx, shutdown_rx) = futures::channel::oneshot::channel();
                let _ = serve_connection(
                    connection,
                    handler,
                    broker,
                    &config,
                    shutdown_rx,
                    ConnAdmission::unbounded(),
                )
                .await;
            });
        }
    });
    bind_addr
}

#[derive(Debug)]
enum Inbound {
    ConnAck { return_code: u8 },
    SubAck { granted: Vec<u8> },
    UnsubAck,
    Publish { topic: Vec<u8>, payload: Vec<u8> },
}
```

Source: `spawn_server` (`proxima-mqtt/tests/pubsub_round_trip.rs:59-97`), in a test that needs no external broker. Run: `cargo test -p proxima-mqtt --features listen --test pubsub_round_trip` (the `[[test]]` entry requires `listen`, `proxima-mqtt/Cargo.toml:104`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `mqtt_real/proxima_connect` (`proxima-protocols/benches/bench_mqtt.rs:331`) / `mqtt_real/mqttbytes_connect` (`proxima-protocols/benches/bench_mqtt.rs:337`; crate `mqttbytes` 0.6.0) | decode one CONNECT packet from bytes; no socket | 9.3231 ns | 99.697 ns | 0.09 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `mqtt_real/proxima_publish_qos0` (`proxima-protocols/benches/bench_mqtt.rs:301`) / `mqtt_real/mqttbytes_publish_qos0` (`proxima-protocols/benches/bench_mqtt.rs:307`; crate `mqttbytes` 0.6.0) | decode one QoS 0 PUBLISH packet from bytes; no socket | 9.3083 ns | 71.392 ns | 0.13 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `mqtt_real/proxima_publish_qos1` (`proxima-protocols/benches/bench_mqtt.rs:316`) / `mqtt_real/mqttbytes_publish_qos1` (`proxima-protocols/benches/bench_mqtt.rs:322`; crate `mqttbytes` 0.6.0) | decode one QoS 1 PUBLISH packet from bytes; no socket | 9.7160 ns | 73.491 ns | 0.13 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `mqtt_workload_route_publish/proxima` (`proxima-protocols/benches/bench_mqtt.rs:395`) / `mqtt_workload_route_publish/mqttbytes` (`proxima-protocols/benches/bench_mqtt.rs:401`; crate `mqttbytes` 0.6.0; route a PUBLISH by topic prefix) | decode one PUBLISH and route it by topic prefix; both arms assert the same answer | 6.5370 ns | 63.071 ns | 0.10 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

Named part of the job: the broker decodes the packets a client sends and routes a PUBLISH by topic. The incumbent arm is `mqttbytes` 0.6.0 (`mqttbytes::v4::read`), the packet crate, not rumqttc itself; it allocates owned typed packets, so the bench header calls these rows incumbent-favouring (`proxima-protocols/benches/bench_mqtt.rs:15-28`) and the delta includes a scope difference. Encode, acks and sockets are not timed.

What proxima adds or lacks for this job:

- Adds: a broker at all, mounted on the same listener as every other protocol.
- Adds: fan-out is `MqttBroker` over `KeyedFanOut` (`proxima-mqtt/src/lib.rs:20-23`).
- Lacks: v5, retained messages, persistent sessions, QoS 2. The example states its own scope: "v3.1.1 only (no v5), QoS0/1 only (QoS2 downgrades), no retained messages, no persistent sessions across reconnects" (`examples/protocol_fleet.rs:269-270`).
- Gap: `.accept("mqtt")`. The crate docs say the open listener mounts MQTT through it (`proxima-mqtt/src/lib.rs:16-17`), but no compiled file calls it: `grep -rn -E 'accept\("mqtt"\)' --include='*.rs' .` returns only the two doc comments `proxima-mqtt/src/lib.rs:17` and `proxima-mqtt/src/any_protocol.rs:2` (run 2026-12-03). The compiled path is `.mqtt(handler)`. Missing example: `Listener::builder().accept("mqtt")` serving one `CONNECT`.

### Connect a client

Through the `Client`, connecting is not a call you make: `CONNECT` runs automatically the first time the client dials (`CONNECT`, `proxima-mqtt/src/client/pipe.rs:6-8`), so the first request you send is the first thing on the wire after the handshake. Build the client. This is a doctest; it opens no socket:

```rust
use proxima::{Client, ClientProtocolExt};

let client = Client::builder().mqtt("mqtt://localhost:1883").build()?;
```

Source: `mqtt` (`src/client/protocol.rs:76-78`). Run: `cargo test -p proxima-lib --doc --features mqtt-client`, which runs every doctest that feature set enables (the method is gated on `mqtt-client`, `src/client/protocol.rs:81-84`). Then one round trip against the listener above, the `PING` verb with an empty path:

```rust
let client = Client::builder().mqtt(format!("mqtt://{bind}")).build()?;
let response = client.call("PING", "").send().await?;
assert_eq!(response.status(), 200);
```

Source: `Client` (`examples/protocol_fleet.rs:302-304`). Run: the same `protocol_fleet` command as above; the client is the second half of `mqtt_section`.

The protocol crate's own API takes a transport and a `MqttClientConfig` directly, with no registry and no DSN. `new` never touches the network; the handshake runs on the first `.call()`:

```rust
use proxima_mqtt::{MqttClientConfig, MqttClientUpstream};
use proxima_net::prime::PrimeTcpUpstream;

let addr = "127.0.0.1:1883".parse().expect("valid socket address");
let transport = PrimeTcpUpstream::new(addr);
let client = MqttClientUpstream::new(transport, MqttClientConfig::default());
```

Source: `MqttClientUpstream` (`proxima-mqtt/src/client/pipe.rs:73-78`), a doctest. Run: `cargo test -p proxima-mqtt --features client --doc`. The default port is 1883 (`proxima-mqtt/src/client/config.rs:16-18`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `mqtt_real/proxima_connect` (`proxima-protocols/benches/bench_mqtt.rs:331`) / `mqtt_real/mqttbytes_connect` (`proxima-protocols/benches/bench_mqtt.rs:337`; crate `mqttbytes` 0.6.0) | decode one CONNECT packet from bytes; no socket | decode one CONNECT packet from bytes; no socket | 9.3231 ns | 99.697 ns | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

Named part of the job: decode the CONNECT packet a client sends on connect, the broker's side of the handshake. The incumbent arm is `mqttbytes` 0.6.0 (`mqttbytes::v4::read`), the packet crate, not rumqttc itself; it allocates owned typed packets, so the bench header calls these rows incumbent-favouring (`proxima-protocols/benches/bench_mqtt.rs:15-28`) and the delta includes a scope difference. Encoding the CONNECT, the CONNACK reply and the socket are not timed.

What proxima adds or lacks for this job:

- Adds: the same two lines connect to any protocol. Only the DSN method changes.
- Adds: the transport is injected (`StreamUpstream`), so the same client runs over prime, tokio or a TLS-wrapped stream (`proxima-mqtt/src/client/pipe.rs:1-4`).
- Lacks: a client-side test against a third-party broker. The round trip above is proxima's client against proxima's listener.

### Publish

The shape through the `Client` is a verb and a body. `PUBLISH`'s body is NUL-delimited segments, `topic \0 qos \0 retain \0 payload` (`PUBLISH`, `proxima-mqtt/src/client/pipe.rs:14-16`), and the reply payload is the raw MQTT wire bytes (`proxima-mqtt/src/client/pipe.rs:18-19`).

Gap, no snippet. No compiled file calls `Client::call("PUBLISH", ..)` against an MQTT DSN: `grep -rn -E 'call\("(PUBLISH|SUBSCRIBE|UNSUBSCRIBE)"' --include='*.rs' . --exclude-dir=target --exclude-dir=.wt --exclude-dir=.claude` returns one line, `examples/protocol_fleet.rs:360`, which is the AMQP section, not MQTT (run 2026-12-03). The wire-level publish from a raw socket is under Subscribe below. Missing example: `Client::builder().mqtt(dsn)` then `.call("PUBLISH", "")` with a body in the documented segment layout.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `mqtt_real/proxima_publish_qos0` (`proxima-protocols/benches/bench_mqtt.rs:301`) / `mqtt_real/mqttbytes_publish_qos0` (`proxima-protocols/benches/bench_mqtt.rs:307`; crate `mqttbytes` 0.6.0) | decode one QoS 0 PUBLISH packet from bytes; no socket | decode one QoS 0 PUBLISH packet from bytes; no socket | 9.3083 ns | 71.392 ns | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `mqtt_real/proxima_publish_qos1` (`proxima-protocols/benches/bench_mqtt.rs:316`) / `mqtt_real/mqttbytes_publish_qos1` (`proxima-protocols/benches/bench_mqtt.rs:322`; crate `mqttbytes` 0.6.0) | decode one QoS 1 PUBLISH packet from bytes; no socket | decode one QoS 1 PUBLISH packet from bytes; no socket | 9.7160 ns | 73.491 ns | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

Named part of the job: decode the PUBLISH packet a publisher puts on the wire. The incumbent arm is `mqttbytes` 0.6.0 (`mqttbytes::v4::read`), the packet crate, not rumqttc itself; it allocates owned typed packets, so the bench header calls these rows incumbent-favouring (`proxima-protocols/benches/bench_mqtt.rs:15-28`) and the delta includes a scope difference. Encoding the PUBLISH, the PUBACK for QoS 1 and the socket are not timed.

What proxima adds or lacks for this job:

- Adds: binary-safe payloads, because the payload is the last of four segments and is split off with `splitn(4, ..)` (`split_publish_body`, `proxima-mqtt/src/client/pipe.rs:224-235`).
- Lacks: a typed `publish(topic, payload)` method; the body is NUL-joined bytes, as with redis.

### Subscribe

Through the `Client`, a `SUBSCRIBE` does not return one response. It rides `Response.stream`: one re-encoded wire frame per pushed item, first the `SUBACK`, then every subsequent `PUBLISH` (`SUBSCRIBE`, `proxima-mqtt/src/client/pipe.rs:20-22`). It also consumes the client's one cached connection, so the next call after a subscription redials (`proxima-mqtt/src/client/pipe.rs:49-52`). The grep under Publish found no compiled call, so this is the same named gap. Missing example: `.call("SUBSCRIBE", "")` with a `filter \0 qos` body and a loop over `Response.stream`.

What does compile is the broker's side of the same exchange, driven from raw sockets with proxima's codec. One connection subscribes to `news/#`; a second publishes to `news/tech`; the first receives the pushed `PUBLISH`:

```rust
async fn publish_delivers_to_a_subscribed_connection_across_two_sockets() {
    let bind_addr = spawn_server(AllowAllExcept {
        forbidden_client_id: None,
    })
    .await;

    let mut subscriber = TcpStream::connect(bind_addr)
        .await
        .expect("connect subscriber");
    let mut subscriber_buf = Vec::new();
    assert_eq!(
        connect(&mut subscriber, &mut subscriber_buf, "subscriber").await,
        0
    );

    let mut sub_wire = Vec::new();
    encode_subscribe(1, &[(b"news/#", 0)], &mut sub_wire);
    subscriber
        .write_all(&sub_wire)
        .await
        .expect("write SUBSCRIBE");
    match read_one(&mut subscriber, &mut subscriber_buf).await {
        Inbound::SubAck { granted } => assert_eq!(granted, vec![0]),
        other => panic!("expected SUBACK, got {other:?}"),
    }

    let mut publisher = TcpStream::connect(bind_addr)
        .await
        .expect("connect publisher");
    let mut publisher_buf = Vec::new();
    assert_eq!(
        connect(&mut publisher, &mut publisher_buf, "publisher").await,
        0
    );

    let mut pub_wire = Vec::new();
    encode_publish(b"news/tech", None, b"hi", 0, false, false, &mut pub_wire);
    publisher.write_all(&pub_wire).await.expect("write PUBLISH");

    match read_one(&mut subscriber, &mut subscriber_buf).await {
        Inbound::Publish { topic, payload } => {
            assert_eq!(topic, b"news/tech");
            assert_eq!(payload, b"hi");
        }
        other => panic!("expected a pushed PUBLISH, got {other:?}"),
    }
}
```

Source: `publish_delivers_to_a_subscribed_connection_across_two_sockets` (`proxima-mqtt/tests/pubsub_round_trip.rs:140-186`); `connect` and `read_one` are the helpers at `proxima-mqtt/tests/pubsub_round_trip.rs:99-137`, and the encoders are the sans-IO functions imported at `proxima-mqtt/tests/pubsub_round_trip.rs:22-24`. Run: `cargo test -p proxima-mqtt --features listen --test pubsub_round_trip publish_delivers_to_a_subscribed_connection_across_two_sockets`. It needs no external broker.

Microbench: the existing route row only matches a PUBLISH by topic prefix. The incumbent here is `mqttbytes`, a codec, not the `rumqttc` client and not a broker, so each arm times codec calls only.

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `mqtt_job_subscribe/proxima` (`proxima-protocols/benches/bench_mqtt.rs:492-497`, closure `proxima_subscribe` `:442`) / `mqtt_job_subscribe/mqttbytes` (`proxima-protocols/benches/bench_mqtt.rs:498-503`, closure `mqttbytes_subscribe` `:459`; crate `mqttbytes` v4) | decode one SUBSCRIBE for `news/#`, encode the SUBACK and encode the forwarded PUBLISH to `news/tech`, into reused buffers; no socket, no broker, no filter matching; wire bytes, SUBACK bytes and PUBLISH bytes are asserted equal before timing (`proxima-protocols/benches/bench_mqtt.rs:482-489`) | 11.254 ns | 88.772 ns | 0.127 (lower is better) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |

Both ranges are inside ±15% (proxima 11.207-11.306 ns, incumbent 88.442-89.159 ns; run of 2026-12-04, i7-9700K 8 cores, Linux 7.3.5-zen1, commit 75a16b1baea). The arms differ in shape: proxima decodes to borrowed filters, while the `mqttbytes` arm copies the wire into a `BytesMut`, decodes to an owned `Subscribe` and allocates a reason-code vec (`proxima-protocols/benches/bench_mqtt.rs:464-471`). The bench header comment says it times decode and the two encodes (`proxima-protocols/benches/bench_mqtt.rs:479`); matching against a stored filter is not timed.

What proxima adds or lacks for this job:

- Adds: a topic-filter match with a `#` wildcard, shown by the `news/#` filter delivering `news/tech`.
- Adds: the codec is sans-IO, so the test above drives it with `encode_subscribe` and `parse_packet` over any byte stream.
- Lacks: delivery above QoS 0. The broker's fan-out is always QoS 0 (`proxima-mqtt/Cargo.toml:3`).
- Gap: a subscription through the universal `Client`, named above.

## Answer table

| question | proxima-mqtt | rumqttc |
|---|---|---|
| MQTT 3.1.1 | yes; CONNECT with protocol level other than 4 is refused (`proxima-mqtt/src/connection.rs:173`) | upstream docs, not verified here |
| MQTT 5 | absent: "there is no v5 property/reason-code parsing" (`proxima-mqtt/src/lib.rs:31-32`; `proxima-protocols/src/mqtt/mod.rs:13-14`) | upstream docs, not verified here |
| client QoS | publish at 0 and 1; QoS 2 is rejected with `ClientError::Protocol` (`proxima-mqtt/src/client/session.rs:19-22,186`); subscribe takes `(filter, qos)` pairs (`proxima-mqtt/src/client/session.rs:199`) | upstream docs, not verified here |
| broker QoS in | answers a publisher's QoS 1 with `PUBACK`, QoS 2 with `PUBREC`, `PUBREL` with `PUBCOMP` (`proxima-mqtt/src/connection.rs:210-231,459-462`) | not a broker library |
| broker QoS out | every delivery is QoS 0 with retain cleared; `SUBACK` granted is always 0 (`proxima-mqtt/src/broker.rs:18-19`, `proxima-mqtt/src/connection.rs:254`, `proxima-mqtt/src/lib.rs:32-36`) | not a broker library |
| retained messages | broker stores none: a late subscriber never sees an earlier publish (`proxima-mqtt/src/lib.rs:37-39`, `proxima-mqtt/src/broker.rs:18-21`); the client can set the retain flag on publish (`proxima-mqtt/src/client/session.rs:163`) | upstream docs, not verified here |
| will | absent: the broker reads the will topic and message and discards them (`proxima-mqtt/src/connection.rs:141-146`); the client config has no will field and `encode_connect` takes none (`proxima-mqtt/src/client/config.rs:59-107`, `proxima-protocols/src/mqtt/encode.rs:52-59`) | upstream docs, not verified here |
| persistence | none: no redelivery bookkeeping (`proxima-mqtt/src/broker.rs:18-19`); the client only counts packet ids (`proxima-mqtt/src/client/session.rs:103,128`); `clean_session` is sent in CONNECT and defaults to true (`proxima-mqtt/src/client/config.rs:59-107`) | upstream docs, not verified here |
| TLS | `mqtts://` is rejected with `MqttConfigError::Tls`, "use a TLS-terminating transport" (`proxima-mqtt/src/client/config.rs:122-127,176-177`); server TLS is the generic `Listener::builder().tls(config)` decorator (`proxima-mqtt/src/pipe.rs:11-14`) | upstream docs, not verified here |
| auth | username and password in the client config, the password flagged sensitive; broker walks them off CONNECT and hands them to a connect handler (`proxima-mqtt/src/client/config.rs:59-107`, `proxima-mqtt/src/connection.rs:136-160`, `proxima-mqtt/src/lib.rs:81-84`) | upstream docs, not verified here |
| keep-alive | `keep_alive` (default 60) is sent in CONNECT; ping is an explicit request, `submit_ping` (`proxima-mqtt/src/client/session.rs:224`, `proxima-mqtt/src/client/pipe.rs:99,147`) | upstream docs, not verified here |
| broker side | `MqttBroker` on `KeyedFanOut` with a wildcard `TopicFilterSet` (`proxima-mqtt/src/broker.rs:12-17,75`, `proxima-mqtt/src/lib.rs:101`); mounted as `MqttAnyProtocol` (`proxima-mqtt/src/any_protocol.rs:77`) | not a broker library |
| `no_std` | codec re-exports only; `--no-default-features` is claimed to link on `thumbv7m-none-eabi` (`proxima-mqtt/src/lib.rs:42-44`); not run here | upstream docs, not verified here |

## Measured

Fresh-run table. Every number comes from one run at commit `930bb0fcb18` on `i7-9700K 8 cores, Linux 7.3.5-zen1`, dated in each row; no number from an earlier run is carried on this page. Time rows, criterion interval midpoint; lower is better. `B` is `proxima-protocols/benches/bench_mqtt.rs`.

The incumbent arm is one of two kinds, named per row. `mqttbytes` is the crate `mqttbytes` 0.6.0, `mqttbytes::v4::read` on a `BytesMut` cursor (`B:289-345`); it allocates owned typed packets, so the file header calls its rows incumbent-favouring and the delta includes a scope difference (`B:15-28`). `parity` is a hand-rolled parser written in the same file (`ParityPacket`, `B:42`), not an incumbent. The route row asserts both arms return the same answer before timing (`B:393`).

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `mqtt_publish_qos0/proxima` (`B:222`) / `mqtt_publish_qos0/parity` (`B:234`; hand-rolled parser) | 5.2209 ns | 6.0090 ns | 0.87 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `mqtt_publish_qos1/proxima` (`B:254`) / `mqtt_publish_qos1/parity` (`B:260`; hand-rolled parser) | 8.7512 ns | 8.2933 ns | 1.06 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `mqtt_connect/proxima` (`B:274`) / `mqtt_connect/parity` (`B:280`; hand-rolled parser) | 8.2951 ns | 8.3384 ns | 0.99 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `mqtt_real/proxima_publish_qos0` (`B:301`) / `mqtt_real/mqttbytes_publish_qos0` (`B:307`; crate `mqttbytes` 0.6.0) | 9.3083 ns | 71.392 ns | 0.13 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `mqtt_real/proxima_publish_qos1` (`B:316`) / `mqtt_real/mqttbytes_publish_qos1` (`B:322`; crate `mqttbytes` 0.6.0) | 9.7160 ns | 73.491 ns | 0.13 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `mqtt_real/proxima_connect` (`B:331`) / `mqtt_real/mqttbytes_connect` (`B:337`; crate `mqttbytes` 0.6.0) | 9.3231 ns | 99.697 ns | 0.09 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `mqtt_workload_route_publish/proxima` (`B:395`) / `mqtt_workload_route_publish/mqttbytes` (`B:401`; crate `mqttbytes` 0.6.0; route a PUBLISH by topic prefix) | 6.5370 ns | 63.071 ns | 0.10 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

7 rows.

```
cargo bench -p proxima-protocols --bench bench_mqtt --features mqtt
```

`required-features = ["mqtt"]` is at `proxima-protocols/Cargo.toml:415`; the `[[bench]]` entry is `:412-415`, and `mqtt = ["link-alloc","dep:thiserror"]` is at `:83`.

## Run it

Run from the repo root.

| target | command |
|---|---|
| codec arms above | `cargo bench -p proxima-protocols --bench bench_mqtt --features mqtt` (`proxima-protocols/Cargo.toml:412-415`) |

Criterion output lands in `target/criterion/`.

## Gaps

| missing bench or arm | what closes it |
|---|---|
| any rumqttc arm: connect, publish, subscribe round trip against one broker | a rumqttc dev-dependency and a bench against `MqttBroker`; neither exists |
| a broker-side arm: `MqttBroker` fan-out against a real MQTT broker under one client load | a harness driving both with one client; none exists |
| v5, will, retained, QoS 2 client, QoS 1/2 delivery, persistence | not implemented; port the feature, then add the arm |
| whether rumqttc embeds mqttbytes | upstream docs; nothing local |

## Where the designs differ

| mechanism | proxima-mqtt | rumqttc |
|---|---|---|
| decode | borrowed `Packet` views over the caller's buffer, no per-packet allocation in the codec; the mqttbytes arm allocates owned packets (`bench_mqtt.rs:15-17,289-294`) | upstream docs, not verified here |
| client state | sans-IO `ClientSession`: bytes in, bytes out, no socket (`proxima-mqtt/src/client/session.rs:1-8`) | upstream docs, not verified here |
| delivery | fan-out routing fabric, QoS 0 out, no store (`proxima-mqtt/src/broker.rs:18-19`) | not a broker library |
| transport | injected `StreamUpstream`; TLS composed outside the crate (`proxima-mqtt/src/client/pipe.rs:3`, `proxima-mqtt/src/pipe.rs:11-14`) | upstream docs, not verified here |
