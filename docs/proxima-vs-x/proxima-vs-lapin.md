# proxima vs lapin

Counterpart: `proxima-amqp`, an AMQP 0-9-1 client pipe (`AmqpClientUpstream`), a blocking driver (`AmqpClient`) and a listener-side broker (`AmqpBroker`, mounted as `AmqpAnyProtocol`), built on a sans-IO frame envelope in `proxima_protocols::amqp` (`proxima-amqp/src/lib.rs:1-22`). Incumbent: lapin. No copy of lapin is in `<cargo registry src>/*/`, `Cargo.lock` or any `Cargo.toml` (`grep -rniE 'rdkafka|lapin|rumqtt|hickory-(resolver|client|server|net)|trust-dns' --include=Cargo.toml --include=Cargo.lock .`, excluding `.wt/`, `target/`, `.claude/`, matches nothing, run 2026-12-03). Every lapin fact is "upstream docs, not verified here".

Status: partial. A codec-level comparison exists against `amq-protocol` 7.2.3 (`./Cargo.lock:100-101`), a wire crate. The bench file's own comment says lapin uses it (`bench_amqp.rs:211-213`); not verified here. No client-vs-client or broker round-trip arm exists. `amq-protocol` is a dev-dependency of `proxima-protocols` (`proxima-protocols/Cargo.toml:363`, pin `./Cargo.toml:133`), so "no incumbent is a dependency" is true of lapin only.

## Use it

Three jobs people use lapin for: publish a message, receive messages from a queue, and serve or consume as part of a connection pool. The second has no compiled proxima source through the universal `Client` and is a named gap. Each job shows proxima's universal front door first (the `Client` or the `Listener`), then the protocol crate's own API, then a Run line and what proxima adds or lacks.

How to read the blocks. Proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation and `///` doc-comment markers are stripped and `// ...` marks lines left out, nothing else is changed. No cargo ran for this page, so none of the commands below was run here; each is the command the file documents, or the `required-features` of its manifest entry.

No lapin code appears on this page. lapin is not in `./Cargo.lock` or the cargo registry copy (the grep is in the opening paragraph; `grep -n -E '^name = "lapin"$' Cargo.lock` returned no line again, 2026-12-03), so there is no locked copy to quote, and a snippet written from memory is a claim nothing here can check. The incumbent side of every job below is "upstream docs, not verified here".

### The two front doors

proxima has one client and one listener for every protocol. `Client::builder` (`src/client/handle.rs:188`) starts a client, and a method from `ClientProtocolExt` (`src/client/protocol.rs:25`) names the protocol and the dial target as a DSN, a connection string such as `amqp://[user:pass@]broker[:port][/vhost]`. `build()` is lazy, so no socket opens until the first `send()` (`src/client/protocol.rs:22-23`). `Client::call` (`src/client/handle.rs:209`) takes a verb and a path and returns a request builder; `send()` runs it.

```rust
use proxima::{Client, ClientProtocolExt};

let client = Client::builder().amqp("amqp://localhost:5672").build()?;
```

Source: `client` (`src/client/protocol.rs:96-98`), a doctest that opens no socket. Run: `cargo test -p proxima-lib --doc --features amqp-client`, which runs every doctest that feature set enables (the method is gated on `amqp-client`, `src/client/protocol.rs:101-103`).

The listener side is `Listener::builder()`. `.any()` (`src/listener/handle.rs:232`) accepts every registered protocol on one port, and `.accept(name)` (`src/listener/handle.rs:252`) accepts exactly one. `.amqp(handler)` is sugar over the same mechanism: it hands a typed handler to `ListenerBuilder::protocol` (`src/listener/handle.rs:278`), as the module doc says (`src/listener/protocol.rs:6-9`). The builder still wants an HTTP `.handle(pipe)` (`src/listener/handle.rs:225-226`).

### Publish a message

Through the `Client` the verb is `PUBLISH` and the body is `exchange`, `routing_key` and message body separated by NUL bytes, split three ways so a NUL inside the message body is safe (`proxima-amqp/src/client/pipe.rs:8-12`).

```rust
let client = Client::builder().amqp(format!("amqp://{bind}")).build()?;
client
    .call("PUBLISH", "")
    .body("\x00orders\x00hello-amqp")
    .send()
    .await?;
```

Source: `client` (`examples/protocol_fleet.rs:358-363`). The body is an empty exchange, routing key `orders` and message `hello-amqp`. Here `bind` is a loopback address the example's own proxima listener serves, so the publish goes from proxima's client to a proxima handler, not to a RabbitMQ broker.

Run: `cargo run -p proxima-lib --example protocol_fleet --features "http1-native,memcached-listener,memcached-client,dns-listener,dns-client,kafka-listener,kafka-client,mqtt-listener,mqtt-client,amqp-listener,amqp-client,sync-wrappers"`. The list is the manifest's `required-features` (`./Cargo.toml:1963-1971`). The file header's own Run line (`examples/protocol_fleet.rs:16-17`) omits `sync-wrappers`, so following the header alone leaves a required feature off. The example runs every protocol section in turn, not only AMQP.

The protocol crate's own API is one level down. `AmqpClientUpstream` (`proxima-amqp/src/client/pipe.rs:44`) is the async client `Pipe` that `Client` builds for you; constructing it by hand takes a transport and a config:

```rust
use proxima_amqp::{AmqpClientConfig, AmqpClientUpstream};
use proxima_net::prime::PrimeTcpUpstream;

let addr = "127.0.0.1:5672".parse().expect("valid socket address");
let transport = PrimeTcpUpstream::new(addr);
let client = AmqpClientUpstream::new(transport, AmqpClientConfig::default());
# let _ = client;
```

Source: `AmqpClientUpstream` (`proxima-amqp/src/client/pipe.rs:60-66`). The `# let _ = client;` line is hidden from rustdoc output and is part of the doctest. It never dials: the protocol-header handshake runs on the first call (`proxima-amqp/src/client/pipe.rs:56-57`). Run: `cargo test -p proxima-amqp --features client --doc`.

The blocking driver, `AmqpClient` (`proxima-amqp/src/client/blocking.rs:25`), has `publish` (`proxima-amqp/src/client/blocking.rs:48`) and `consume` (`proxima-amqp/src/client/blocking.rs:65`) over any `Read + Write` stream. No compiled file calls either: `grep -rn -E 'AmqpClient::' --include='*.rs' .` returns only a doc-comment link (`proxima-amqp/src/client/blocking.rs:13`, run 2026-12-03). Missing example: `AmqpClient::publish` over a scripted stream, as the memcached blocking driver has.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `amqp_job_publish-a-message/proxima` (`proxima-protocols/benches/bench_amqp.rs:470-475`) / `amqp_job_publish-a-message/amq_protocol` (`proxima-protocols/benches/bench_amqp.rs:476-481`; crate `amq-protocol`) | encode one basic.publish (method frame, content header frame, body frame) into a reused buffer; no socket | 58.687 ns | 138.69 ns | 0.423 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 |

Parity is asserted before timing: both arms emit identical bytes (`proxima-protocols/benches/bench_amqp.rs:466-467`). The incumbent arm is the `amq-protocol` codec encoding pre-built frames, not the lapin client (`proxima-protocols/benches/bench_amqp.rs:393-399`). The low-to-high range of both rows is inside 15% of the middle value.

What proxima adds or lacks for this job:

- Adds: one call shape for every protocol; only the DSN method and the NUL-delimited body convention are AMQP-specific.
- Lacks: exchange and queue declaration, binding and acks from the client. It publishes and consumes only (`proxima-amqp/src/client/blocking.rs:48,65`), on one fixed channel (`proxima-amqp/src/client/session.rs:33-36`).
- Lacks: TLS. `amqps://` is rejected with `AmqpConfigError::Tls` (`proxima-amqp/src/client/config.rs:82-83,138-139`).

### Receive messages

Gap, no snippet through the front door. The `Client` has a `CONSUME` verb, whose reply streams each delivery's body as one chunk on `Response.stream` (`proxima-amqp/src/client/pipe.rs:13-14`), and `exchange` dispatches it (`proxima-amqp/src/client/pipe.rs:82`). No compiled file sends it: `grep -rn -E 'call\("(CONSUME|FETCH|METADATA)"' --include='*.rs' .` returns 0 lines (run 2026-12-03). The nearest compiled thing is a sans-IO test that feeds scripted bytes into `ClientSession` and reads back `ConsumeOk` and `Delivery` steps, with no transport (`consume_ok_and_delivery_round_trip`, `proxima-amqp/src/client/session.rs:487`). Missing example: `Client::builder().amqp(dsn)`, `call("CONSUME", ..)` against the example's own listener, reading `Response.stream`.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `amqp_job_receive-messages/proxima` (`proxima-protocols/benches/bench_amqp.rs:497-499`; helper `:429`) / `amqp_job_receive-messages/amq_protocol` (`proxima-protocols/benches/bench_amqp.rs:500-502`; helper `:446-457`; crate `amq-protocol`) | decode one basic.deliver method frame, its content header and its body from the same bytes into exchange, routing key and body; no socket | 34.467 ns | 217.90 ns | 0.158 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 |

Parity is asserted before timing: both arms return the same exchange, routing key and body (`proxima-protocols/benches/bench_amqp.rs:489-494`). The incumbent arm is the `amq-protocol` codec, not the lapin client, and it parses method arguments into typed values. The low-to-high range of both rows is inside 15% of the middle value.

### Serve the protocol

lapin is a client library, so there is no lapin side of this job. proxima can also be the server. A handler is a `SendPipe`, proxima's one async step type: a request type `In` goes in and `Result<Out, Err>` comes out. For AMQP `In` is `AmqpPipeRequest` and `Out` is `AmqpPipeReply`; the example's handler records every publish it receives.

```rust
impl SendPipe for RecordPublishes {
    type In = AmqpPipeRequest;
    type Out = AmqpPipeReply;
    type Err = ProximaError;

    async fn call(&self, request: AmqpPipeRequest) -> Result<AmqpPipeReply, ProximaError> {
// ...
```

Source: `RecordPublishes` (`examples/protocol_fleet.rs:327-332`); the body pushes `request.payload` onto a list and replies `Response::typed(200, ())` (`examples/protocol_fleet.rs:333-339`). Mounting it on the universal listener, then reading back what the handler saw:

```rust
let bind = free_loopback_addr()?;
let server = Listener::builder()
    .bind(bind)
    .tcp()
    .handle(into_handle(NullHttp))
    .amqp(into_amqp_handle(recorder))
    .serve()
    .await?;
```

Source: `Listener` (`examples/protocol_fleet.rs:349-356`). `NullHttp` answers every HTTP request with 404; it satisfies the `.handle(..)` the builder wants (`examples/protocol_fleet.rs:35-48`).

```rust
let recorded = seen
    .lock()
    .unwrap_or_else(|poisoned| poisoned.into_inner())
    .clone();
assert_eq!(
    recorded.len(),
    1,
    "the handler must observe exactly one basic.publish"
);
assert_eq!(recorded[0].body, b"hello-amqp");
```

Source: `recorded` (`examples/protocol_fleet.rs:366-375`). Run: the `protocol_fleet` command above; this listener and the publish in the previous job are one round trip. The in-tree `AmqpBroker` (`proxima-amqp/src/lib.rs:30-34`) is the other server shape; it is mounted through `AmqpAnyProtocol` (`proxima-amqp/src/lib.rs:35-37`); this section shows the handler form only.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `amqp_real/proxima_method` (`proxima-protocols/benches/bench_amqp.rs:223`) / `amqp_real/amq_protocol_method` (`proxima-protocols/benches/bench_amqp.rs:229`; crate `amq-protocol` 7.2.3) | decode one method frame (connection.close-ok); frame envelope only, no socket | 5.3915 ns | 32.713 ns | 0.16 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `amqp_real/proxima_body` (`proxima-protocols/benches/bench_amqp.rs:236`) / `amqp_real/amq_protocol_body` (`proxima-protocols/benches/bench_amqp.rs:242`; crate `amq-protocol` 7.2.3) | decode one body frame; no socket | 5.2202 ns | 26.691 ns | 0.20 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `amqp_real/proxima_heartbeat` (`proxima-protocols/benches/bench_amqp.rs:249`) / `amqp_real/amq_protocol_heartbeat` (`proxima-protocols/benches/bench_amqp.rs:255`; crate `amq-protocol` 7.2.3) | decode one heartbeat frame; no socket | 5.2223 ns | 18.176 ns | 0.29 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `amqp_workload_classify_method/proxima` (`proxima-protocols/benches/bench_amqp.rs:320`) / `amqp_workload_classify_method/amq_protocol` (`proxima-protocols/benches/bench_amqp.rs:326`; crate `amq-protocol` 7.2.3) | decode one method frame and return its class id; both arms assert the same class before timing | 2.2761 ns | 32.391 ns | 0.07 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

Named part of the job: the listener decodes the frames a client sends. The frames are connection.close-ok (method), a body frame and a heartbeat, not basic.publish. The incumbent arm is `amq-protocol` 7.2.3, a wire crate that the bench file says lapin uses (`proxima-protocols/benches/bench_amqp.rs:210-213`); lapin itself is not benched. The method and body rows are scope-mismatched by the bench's own comment (`proxima-protocols/benches/bench_amqp.rs:211-216`): amq-protocol parses method arguments into typed values and proxima leaves them as borrowed slices.

What proxima adds or lacks for this job:

- Adds: a server at all, with direct, fanout and topic exchanges (`proxima-amqp/src/broker.rs:46-50`).
- Lacks: persistence and consumer acks; the broker accepts `basic.ack` and does nothing (`proxima-amqp/src/connection.rs:532-535`).
- Gap: `.any()` and `.accept("amqp")`. The crate docs say the open listener mounts AMQP through `.accept("amqp")` (`proxima-amqp/src/lib.rs:35-38`), but no compiled file calls it: `grep -rn -E 'accept\("(redis|memcached|amqp|kafka)"\)' --include='*.rs' .` returns only doc comments (9 lines, run 2026-12-03). The compiled path is `.amqp(handler)`. Missing example: `Listener::builder().accept("amqp")` receiving one publish.

### Connection pool and channels

Gap, no snippet. `AmqpClientUpstream` keeps one cached, already-handshaken connection, "pool of one", and a `CONSUME` takes it for the life of the returned stream (`proxima-amqp/src/client/pipe.rs:37-43`). The session has one fixed channel (`proxima-amqp/src/client/session.rs:33-36`). `grep -rn -i pool proxima-amqp/src` returns only that doc line (`proxima-amqp/src/client/pipe.rs:39`, run 2026-12-03). Missing example: N concurrent publishers against one `Client`, with a decision on whether a pool and multiple channels are wanted at all.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `amqp_jobs/pool/proxima/1` (`tools/vsx-arms/benches/amqp_jobs.rs:152-154`) / `amqp_jobs/pool/lapin/1` (`tools/vsx-arms/benches/amqp_jobs.rs:155-157`) | 1 basic.publish through one client handle to a loopback broker, no broker ack awaited, wall clock per batch | 6.6080 µs | 9.3604 µs | 0.706 (proxima faster) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 |
| `amqp_jobs/pool/proxima/8` (`tools/vsx-arms/benches/amqp_jobs.rs:152-154`) / `amqp_jobs/pool/lapin/8` (`tools/vsx-arms/benches/amqp_jobs.rs:155-157`) | 8 concurrent basic.publish through one client handle, same broker | 38.322 µs | 20.095 µs | 1.91 (proxima slower) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 |
| `amqp_jobs/pool/proxima/64` (`tools/vsx-arms/benches/amqp_jobs.rs:152-154`) / `amqp_jobs/pool/lapin/64` (`tools/vsx-arms/benches/amqp_jobs.rs:155-157`) | 64 concurrent basic.publish through one client handle, same broker | 301.88 µs | 148.17 µs | 2.04 (proxima slower) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 |

The bench file has a lapin arm, one connection with a channel per publisher, which it marks as favoring the incumbent (`tools/vsx-arms/benches/amqp_jobs.rs:6-8`). Proxima is faster at 1 publisher (0.706 times) and slower at 8 (1.91 times) and 64 (2.04 times). Both arms publish without waiting for a broker ack (`tools/vsx-arms/benches/amqp_jobs.rs:8-9`). Every interval is inside 15% of the middle value.

## Answer table

| question | proxima-amqp | lapin |
|---|---|---|
| protocol | AMQP 0-9-1 only; protocol header and `connection.start` handshake (`proxima-amqp/src/fsm.rs`, `proxima-amqp/src/lib.rs:1-22`) | upstream docs, not verified here |
| methods decoded | connection start/start-ok/tune/tune-ok/open/close, channel open/close, exchange.declare, queue.declare, queue.bind, basic qos/consume/cancel/publish/deliver/ack/nack (`proxima-amqp/src/method.rs:78-201`) | upstream docs, not verified here |
| not decoded | `channel.flow`, `basic.get`, `queue.{purge,unbind,delete}`, `exchange.delete`, `tx.*`, `confirm.*` give `MethodError::Unsupported` and a `connection.close` (`proxima-amqp/src/lib.rs:71-75`, `proxima-amqp/src/method.rs:70,448`) | upstream docs, not verified here |
| client operations | `publish` and `consume` only (`proxima-amqp/src/client/blocking.rs:48,65`); no exchange.declare, queue.declare, queue.bind or ack (a grep of `proxima-amqp/src/client/` for `QueueDeclare`, `ExchangeDeclare`, `QueueBind` and `BasicAck` returns nothing, re-run 2026-12-03) | upstream docs, not verified here |
| channels | one channel, fixed (`proxima-amqp/src/client/session.rs:33-36`, "multiple concurrent channels is out of this MVP's scope") | upstream docs, not verified here |
| consumer acks, confirms | none: the client consumes with `no_ack` as passed by `queue_consume(queue, b"", false)` (`proxima-amqp/src/client/blocking.rs:66`) and never sends `basic.ack`; the broker accepts `basic.ack`/`nack` and does nothing (`proxima-amqp/src/connection.rs:532-535`; `proxima-amqp/src/lib.rs:57-59`) | upstream docs, not verified here |
| persistence | none: a publish to a queue with no consumer is dropped; `queue.declare-ok` `message-count` is always 0 (`proxima-amqp/src/lib.rs:53-56`, `proxima-amqp/src/connection.rs:463`) | upstream docs, not verified here |
| exchange kinds | `direct`, `fanout`, `topic`; `headers` fails with `channel.close` (`proxima-amqp/src/broker.rs:46-50`, `proxima-amqp/src/lib.rs:68-70`) | upstream docs, not verified here |
| SASL | client sends mechanism `PLAIN` (`proxima-amqp/src/client/session.rs:372`); broker decodes `start-ok` but admits any client (`proxima-amqp/src/lib.rs:63-67`) | upstream docs, not verified here |
| TLS | `amqps://` is rejected with `AmqpConfigError::Tls`, "use a TLS-terminating transport" (`proxima-amqp/src/client/config.rs:82-83,138-139`); server TLS is the generic `Listener::builder().tls(config)` (`proxima-amqp/src/pipe.rs:11-13`) | upstream docs, not verified here |
| config | `AmqpClientConfig`: host, port, username, password (sensitive), virtual_host; `amqp://` DSN (`proxima-amqp/src/client/config.rs:32-81`) | upstream docs, not verified here |
| `no_std` | sans-IO half is `no_std` + alloc; cell `proxima-amqp-bare` of `scripts/thumbv7m-cliff-gate.sh` is claimed to prove it (`proxima-amqp/src/lib.rs:77-83`); not run here | upstream docs, not verified here |

## Measured

Fresh-run table. Every number comes from one run at commit `930bb0fcb18` on `i7-9700K 8 cores, Linux 7.3.5-zen1`, dated in each row; no number from an earlier run is carried on this page. Time rows, criterion interval midpoint; lower is better. `B` is `proxima-protocols/benches/bench_amqp.rs`.

The incumbent arm is one of two kinds, named per row. `amq_protocol` is the crate `amq-protocol` 7.2.3, `amq_protocol::frame::parse_frame` (`B:210-263`). `parity` is a hand-rolled parser written in the same file (`ParityFrame`, `B:33`), not an incumbent. The `amq_protocol` arm parses method arguments into typed values while proxima leaves them as borrowed slices, so the bench file calls it scope-mismatched (`B:211-216`). The classify row asserts both arms return the same class id before timing (`B:318`).

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `amqp_method/proxima` (`B:147`) / `amqp_method/parity` (`B:153`; hand-rolled parser) | 5.3727 ns | 2.8948 ns | 1.86 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `amqp_body/proxima` (`B:167`) / `amqp_body/parity` (`B:177`; hand-rolled parser) | 1.4563 ns | 1.4514 ns | 1.00 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `amqp_heartbeat/proxima` (`B:195`) / `amqp_heartbeat/parity` (`B:201`; hand-rolled parser) | 5.1977 ns | 2.2841 ns | 2.28 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `amqp_real/proxima_method` (`B:223`) / `amqp_real/amq_protocol_method` (`B:229`; crate `amq-protocol` 7.2.3) | 5.3915 ns | 32.713 ns | 0.16 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `amqp_real/proxima_body` (`B:236`) / `amqp_real/amq_protocol_body` (`B:242`; crate `amq-protocol` 7.2.3) | 5.2202 ns | 26.691 ns | 0.20 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `amqp_real/proxima_heartbeat` (`B:249`) / `amqp_real/amq_protocol_heartbeat` (`B:255`; crate `amq-protocol` 7.2.3) | 5.2223 ns | 18.176 ns | 0.29 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `amqp_workload_classify_method/proxima` (`B:320`) / `amqp_workload_classify_method/amq_protocol` (`B:326`; crate `amq-protocol` 7.2.3) | 2.2761 ns | 32.391 ns | 0.07 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

7 rows.

```
cargo bench -p proxima-protocols --bench bench_amqp --features amqp
```

`required-features = ["amqp"]` is at `proxima-protocols/Cargo.toml:420`; the `[[bench]]` entry is `:417-420`, and `amqp = ["dep:thiserror"]` is at `:85`.

## Run it

Run from the repo root.

| target | command |
|---|---|
| codec arms above | `cargo bench -p proxima-protocols --bench bench_amqp --features amqp` (`proxima-protocols/Cargo.toml:417-420`) |

Criterion output lands in `target/criterion/`.

## Gaps

| missing bench or arm | what closes it |
|---|---|
| a lapin arm for declare and consume | the pool arm only publishes; proxima's client cannot declare a queue, so a round trip needs the client extended first |
| a broker-side arm: `AmqpBroker` fan-out against a real AMQP broker under one client load | a harness driving both with one client; none exists |
| broker semantics: persistence, confirms, acks, `headers` exchange, `basic.get`, tx | not implemented (`proxima-amqp/src/lib.rs:53-75`); port the feature, then add the arm |
| lapin feature list | upstream docs; nothing local |

## Where the designs differ

| mechanism | proxima-amqp | lapin |
|---|---|---|
| decode scope | envelope borrowed from the buffer; method arguments decoded in this crate for a broker subset (`proxima-amqp/src/lib.rs:4-22`) | upstream docs, not verified here |
| state machine | one sans-IO `fsm::Connection` serves both the listener and the client session (`proxima-amqp/src/client/session.rs:8-11`) | upstream docs, not verified here |
| broker routing | exchange to queue fan-out; each queue is a `KeyedFanOut`, live delivery, no store (`proxima-amqp/src/broker.rs:7,14-23`, `proxima-amqp/src/lib.rs:53-56`) | not a broker library |
| client transport | injected `StreamUpstream` (`proxima-amqp/src/client/pipe.rs:44`) | upstream docs, not verified here |
