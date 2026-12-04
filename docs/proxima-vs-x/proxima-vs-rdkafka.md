# proxima vs rdkafka

Counterpart: `proxima-kafka`, a facade over a sans-IO v0 Produce/Fetch/Metadata/ApiVersions body codec: an async client pipe (`KafkaClientUpstream`), a blocking driver (`KafkaClient`) and a listener-side in-memory broker facade (`proxima-kafka/src/lib.rs:1-39`). Incumbent: rdkafka. No copy of rdkafka, and no Kafka client crate of any kind, is in `<cargo registry src>/*/`, `Cargo.lock` or any `Cargo.toml` (grep, below). Every rdkafka fact is "upstream docs, not verified here", including the claim that it binds a C library.

Status: not measured. No client-vs-client arm exists. The one incumbent arm is a header decode against the `kafka-protocol` wire crate, which is not a client.

What hurts first: proxima-kafka speaks API version 0 of four requests and nothing else (`proxima-kafka/src/wire.rs:70-75`). It has no consumer groups, offset commit, compression, SASL, TLS, idempotent producer or transactions. It does not replace an rdkafka producer or consumer.

Dependency grep, run 2026-12-03: `grep -rniE 'rdkafka|lapin|rumqtt|hickory-(resolver|client|server|net)|trust-dns' --include=Cargo.toml --include=Cargo.lock .` (excluding `.wt/`, `target/`, `.claude/`) matches nothing. The codec crates are different: `kafka-protocol` 0.17.0 is a dev-dependency of `proxima-protocols` (`proxima-protocols/Cargo.toml:368`, pin `./Cargo.toml:188`, `./Cargo.lock:2719-2720`), and its registry copy exists. It is a wire crate, not a client.

## Use it

Three jobs people use rdkafka for: produce a message, consume messages, and serve or share a connection. The second has no compiled proxima source and is a named gap. Each job shows proxima's universal front door first (the `Client` or the `Listener`), then the protocol crate's own API, then a Run line and what proxima adds or lacks. Read the "what hurts first" paragraph above before swapping: proxima-kafka speaks v0 of four requests and is not an rdkafka replacement.

How to read the blocks. Proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation and `///` doc-comment markers are stripped and `// ...` marks lines left out, nothing else is changed. No cargo ran for this page, so none of the commands below was run here; each is the command the file documents, or the `required-features` of its manifest entry.

No rdkafka code appears on this page. rdkafka is not in `./Cargo.lock` or the cargo registry copy (the grep is above; `grep -n -E '^name = "rdkafka"$' Cargo.lock` returned no line again, 2026-12-03), so there is no locked copy to quote, and a snippet written from memory is a claim nothing here can check. The incumbent side of every job below is "upstream docs, not verified here".

### The two front doors

proxima has one client and one listener for every protocol. `Client::builder` (`src/client/handle.rs:188`) starts a client, and a method from `ClientProtocolExt` (`src/client/protocol.rs:25`) names the protocol and the dial target as a DSN, a connection string such as `kafka://broker[:port]`. `build()` is lazy, so no socket opens until the first `send()` (`src/client/protocol.rs:22-23`). `Client::call` (`src/client/handle.rs:209`) takes a verb and a path and returns a request builder; `send()` runs it.

```rust
use proxima::{Client, ClientProtocolExt};

let client = Client::builder().kafka("kafka://localhost:9092").build()?;
```

Source: `client` (`src/client/protocol.rs:66-68`), a doctest that opens no socket. Run: `cargo test -p proxima-lib --doc --features kafka-client`, which runs every doctest that feature set enables (the method is gated on `kafka-client`, `src/client/protocol.rs:71-73`).

The listener side is `Listener::builder()`. `.any()` (`src/listener/handle.rs:232`) accepts every registered protocol on one port, and `.accept(name)` (`src/listener/handle.rs:252`) accepts exactly one. `.kafka(handler)` is sugar over the same mechanism: it hands a typed handler to `ListenerBuilder::protocol` (`src/listener/handle.rs:278`), as the module doc says (`src/listener/protocol.rs:6-9`). The builder still wants an HTTP `.handle(pipe)` (`src/listener/handle.rs:225-226`).

### Produce a message

Through the `Client` the verb names the operation, one of `PRODUCE`, `FETCH` or `METADATA` (`proxima-kafka/src/client/pipe.rs:8-9`), and the body is the same binary encoding the real wire uses, built by `RequestBody::encode` (`proxima-kafka/src/client/pipe.rs:10-11`). The caller encodes the request and decodes the reply with `decode_response`; there is no typed `produce` on the `Client` itself.

```rust
let client = Client::builder().kafka(format!("kafka://{bind}")).build()?;
let request = RequestBody::Produce(ProduceRequest {
    acks: 1,
    timeout_ms: 100,
    topics: vec![ProduceTopicData {
        topic: "orders".to_string(),
        partitions: vec![ProducePartitionData {
            partition: 0,
            record_set: bytes::Bytes::new(),
        }],
    }],
});
let response = client
    .call("PRODUCE", "")
    .body(request.encode())
    .send()
    .await?;
let body = response.bytes().await?;
let decoded = decode_response(ApiKey::Produce.to_i16(), &body)
    .map_err(|error| ProximaError::Decode(format!("kafka decode: {error}")))?;
let ResponseBody::Produce(produce_response) = decoded else {
    return Err(ProximaError::Upstream("expected a Produce reply".into()));
};
```

Source: `client` (`examples/protocol_fleet.rs:238-260`). `record_set` is empty here; the facade carries record sets as an opaque blob and never parses them (`proxima-kafka/src/lib.rs:47-53`). `bind` is a loopback address the example's own proxima listener serves, so the produce goes from proxima's client to a proxima handler, not to a Kafka broker.

Run: `cargo run -p proxima-lib --example protocol_fleet --features "http1-native,memcached-listener,memcached-client,dns-listener,dns-client,kafka-listener,kafka-client,mqtt-listener,mqtt-client,amqp-listener,amqp-client,sync-wrappers"`. The list is the manifest's `required-features` (`./Cargo.toml:1963-1971`). The file header's own Run line (`examples/protocol_fleet.rs:16-17`) omits `sync-wrappers`, so following the header alone leaves a required feature off. The example runs every protocol section in turn, not only Kafka.

The protocol crate's own API is one level down. `KafkaClientUpstream` (`proxima-kafka/src/client/pipe.rs:42`) is the async client `Pipe` that `Client` builds for you, and it has typed `produce` (`proxima-kafka/src/client/pipe.rs:85`) and `fetch` (`proxima-kafka/src/client/pipe.rs:102`) methods that take and return the wire structs. Constructing it by hand takes a transport and a config:

```rust
use proxima_kafka::{KafkaClientConfig, KafkaClientUpstream};
use proxima_net::prime::PrimeTcpUpstream;

let addr = "127.0.0.1:9092".parse().expect("valid socket address");
let transport = PrimeTcpUpstream::new(addr);
let client = KafkaClientUpstream::new(transport, KafkaClientConfig::default());
# let _ = client;
```

Source: `KafkaClientUpstream` (`proxima-kafka/src/client/pipe.rs:62-68`). The `# let _ = client;` line is hidden from rustdoc output and is part of the doctest. It never dials: the TCP connect and the `ApiVersions` handshake run on the first call (`proxima-kafka/src/client/pipe.rs:58-59`). Run: `cargo test -p proxima-kafka --features client --doc`. No compiled file calls the typed `produce` or `fetch`, or the blocking `KafkaClient`: `grep -rn -E 'KafkaClient::' --include='*.rs' .` returns no line (run 2026-12-03).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `kafka_job_produce-a-message/proxima` (`proxima-protocols/benches/bench_kafka.rs:450-456`) / `kafka_job_produce-a-message/kafka_protocol` (`proxima-protocols/benches/bench_kafka.rs:457-463`; crate `kafka-protocol`) | encode one PRODUCE request for topic `orders` and decode its canned reply, each codec at the lowest version it speaks (proxima v0, kafka-protocol v3, `proxima-protocols/benches/bench_kafka.rs:216-217`); no socket | 180.32 ns | 248.88 ns | 0.725 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 |

Parity is asserted before timing: both codecs decode the other's request to the same ask and both replies to the same answer (`proxima-protocols/benches/bench_kafka.rs:446-447`). The incumbent arm is the `kafka-protocol` codec, not rdkafka, and the two arms speak different API versions, so the delta includes that difference. The low-to-high range of both rows is inside 15% of the middle value.

What proxima adds or lacks for this job:

- Adds: one call shape for every protocol; the verb names and the wire body encoding are the only Kafka-specific parts.
- Lacks: everything beyond API version 0 of Produce, Fetch, Metadata and ApiVersions, including compression, idempotent producers and transactions (`proxima-kafka/src/lib.rs:47-58`).
- Lacks: SASL and TLS in the crate itself. `KafkaClientConfig` holds `host`, `port` and `client_id` only (`proxima-kafka/src/client/config.rs:48-53`).

### Consume messages

Gap, no snippet. The `Client` has a `FETCH` verb (`proxima-kafka/src/client/pipe.rs:169`) and `KafkaClientUpstream` has a typed `fetch` (`proxima-kafka/src/client/pipe.rs:102`). No compiled file sends it: `grep -rn -E 'call\("(CONSUME|FETCH|METADATA)"' --include='*.rs' .` returns 0 lines (run 2026-12-03). The nearest compiled thing is a sans-IO test that submits a `FetchRequest` to `ClientSession` and feeds it a reply with a wrong correlation id, which is an error-path test, not a consume (`mismatched_correlation_id_is_a_protocol_error`, `proxima-kafka/src/client/session.rs:390`). Consumer groups and offset commit do not exist (`proxima-kafka/src/lib.rs:57-58`), so a `FETCH` reads one named topic, partition and offset and nothing tracks position for you. Missing example: `call("FETCH", ..)` against the example's own listener, decoding the `FetchResponse`.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `kafka_job_consume-messages/proxima` (`proxima-protocols/benches/bench_kafka.rs:475-481`) / `kafka_job_consume-messages/kafka_protocol` (`proxima-protocols/benches/bench_kafka.rs:482-488`; crate `kafka-protocol`) | encode one FETCH request and decode its canned reply to records, each codec at the lowest version it speaks (proxima v0, kafka-protocol v4, `proxima-protocols/benches/bench_kafka.rs:216,218`); no socket | 195.31 ns | 289.70 ns | 0.674 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 |

Parity is asserted before timing: both codecs decode the other's request to the same ask and both replies to the same answer (`proxima-protocols/benches/bench_kafka.rs:471-472`). The incumbent arm is the `kafka-protocol` codec, not an rdkafka consumer, and the API versions differ. The low-to-high range of both rows is inside 15% of the middle value.

### Serve the protocol

rdkafka is a client library, so there is no rdkafka side of this job. proxima can also be the server. A handler is a `SendPipe`, proxima's one async step type: a request type `In` goes in and `Result<Out, Err>` comes out. For Kafka `In` is `RequestBody` and `Out` is `ResponseBody`.

```rust
struct EchoProduce;

impl SendPipe for EchoProduce {
    type In = RequestBody;
    type Out = ResponseBody;
    type Err = ProximaError;

    async fn call(&self, request: RequestBody) -> Result<ResponseBody, ProximaError> {
        match request {
            RequestBody::Produce(_) => Ok(ResponseBody::Produce(ProduceResponse::default())),
            _ => Err(ProximaError::Upstream("unexpected api".into())),
        }
    }
}
```

Source: `EchoProduce` (`examples/protocol_fleet.rs:214-227`). Mounting it on the universal listener:

```rust
let bind = free_loopback_addr()?;
let server = Listener::builder()
    .bind(bind)
    .tcp()
    .handle(into_handle(NullHttp))
    .kafka(into_kafka_handle(EchoProduce))
    .serve()
    .await?;
```

Source: `Listener` (`examples/protocol_fleet.rs:229-236`). `NullHttp` answers every HTTP request with 404; it satisfies the `.handle(..)` the builder wants (`examples/protocol_fleet.rs:35-48`). Run: the `protocol_fleet` command above, which serves this listener for the round trip in the previous job.

`.kafka(handler)` carries no config argument (`examples/protocol_fleet.rs:13-14`). To pass a `KafkaServerConfig`, build the protocol candidate yourself and give it to `.any().protocol(..)`, the open universal listener's own door:

```rust
let built = KafkaServerConfig::builder()
    .max_message_bytes(4096)
    .advertised_port(9093)
    .build();
```

Source: `built` (`examples/protocol_fleet.rs:400-403`). Then the listener that takes it:

```rust
let configured =
    KafkaAnyProtocol::new("kafka", into_kafka_handle(EchoProduce)).with_config(built);
let server = Listener::builder()
    .bind(bind)
    .tcp()
    .handle(into_handle(NullHttp))
    .any()
    .protocol(configured)
    .serve()
    .await?;
```

Source: `configured` (`examples/protocol_fleet.rs:443-452`). The same config also loads from a TOML file, and the example asserts the two are equal (`examples/protocol_fleet.rs:406-418`). Run: the `protocol_fleet` command above; this is its last section.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `kafka_header_parse/proxima` (`proxima-protocols/benches/bench_kafka.rs:170`) / `kafka_header_parse/kafka_protocol` (`proxima-protocols/benches/bench_kafka.rs:185`; crate `kafka-protocol` 0.17.0) | decode one request header (api key, version, correlation id, client id) from the same payload bytes; no socket | 2.4898 ns | 30.122 ns | 0.08 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `kafka_header_parse/proxima` (`proxima-protocols/benches/bench_kafka.rs:170`) / `kafka_header_parse/parity` (`proxima-protocols/benches/bench_kafka.rs:176`; hand-rolled parser) | same header decode against the hand-rolled parser (not an incumbent) | 2.4898 ns | 2.0719 ns | 1.20 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `kafka_frame_parse/proxima` (`proxima-protocols/benches/bench_kafka.rs:145`) / `kafka_frame_parse/parity` (`proxima-protocols/benches/bench_kafka.rs:151`; hand-rolled parser) | read the length prefix and slice one frame; hand-rolled parser (not an incumbent) | 1.0502 ns | 1.0881 ns | 0.97 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `kafka_peek_size/proxima` (`proxima-protocols/benches/bench_kafka.rs:125`) / `kafka_peek_size/parity` (`proxima-protocols/benches/bench_kafka.rs:131`; hand-rolled parser) | read the 4-byte length prefix only; hand-rolled parser (not an incumbent) | 830.89 ps | 827.99 ps | 1.00 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

Named part of the job: the listener reads the length prefix, slices one frame and decodes the request header of what a producer sends. Only the `kafka_header_parse/kafka_protocol` row has an incumbent crate, `kafka-protocol` 0.17.0, not rdkafka; the bench header marks that group incumbent-favouring because the crate decodes to an owned `RequestHeader` (`proxima-protocols/benches/bench_kafka.rs:29-32`). The other rows compare against a hand-rolled parser in the bench file, not an incumbent.

What proxima adds or lacks for this job:

- Adds: an in-memory broker with a per-topic-partition log and a Fetch long-poll (`proxima-kafka/src/broker.rs:21,93`); this section's handler is an echo, not that broker.
- Adds: server config is data as well as a builder, per the example's own comparison above.
- Gap: `.accept("kafka")`. The crate docs say the open listener mounts Kafka through `.accept("kafka")` (`proxima-kafka/src/lib.rs:25-26`), but no compiled file calls it: `grep -rn -E 'accept\("(redis|memcached|amqp|kafka)"\)' --include='*.rs' .` returns only doc comments (9 lines, run 2026-12-03). The compiled paths are `.kafka(handler)` and `.any().protocol(..)`. Missing example: `Listener::builder().accept("kafka")` answering one `ApiVersions`.

### Connection sharing

Gap, no snippet. `KafkaClientUpstream` keeps one cached connection, "pool of one" (`proxima-kafka/src/client/pipe.rs:39-41`). `grep -rn -i pool proxima-kafka/src` returns only that doc line (`proxima-kafka/src/client/pipe.rs:40`, run 2026-12-03). Missing example: N concurrent producers against one `Client`, with a decision on whether a pool is wanted at all.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `kafka_jobs/connection_share/proxima/1` (`tools/vsx-arms/benches/kafka_jobs.rs:291-293`) / `kafka_jobs/connection_share/rdkafka/1` (`tools/vsx-arms/benches/kafka_jobs.rs:295-297`) | 1 producer sends 1 message through one client handle to a loopback broker, wall clock until the ack is back | 44.449 µs | 38.315 µs (range 31.144 to 47.788 µs, wider than ±15%) | 1.16 (proxima slower) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 |
| `kafka_jobs/connection_share/proxima/8` (`tools/vsx-arms/benches/kafka_jobs.rs:291-293`) / `kafka_jobs/connection_share/rdkafka/8` (`tools/vsx-arms/benches/kafka_jobs.rs:295-297`) | 8 concurrent producers, one message each, same broker | 239.26 µs | 45.510 µs (range 33.707 to 60.725 µs, wider than ±15%) | 5.26 (proxima slower) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 |
| `kafka_jobs/connection_share/proxima/64` (`tools/vsx-arms/benches/kafka_jobs.rs:291-293`) / `kafka_jobs/connection_share/rdkafka/64` (`tools/vsx-arms/benches/kafka_jobs.rs:295-297`) | 64 concurrent producers, one message each, same broker | 1.4249 ms | 100.62 µs | 14.2 (proxima slower) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 |

Proxima is slower at every concurrency, and the gap grows from 1.16 times at 1 producer to 14.2 times at 64 (run of 2026-12-04, i7-9700K 8 cores, Linux 7.3.5-zen1, commit 75a16b1baea). The bench file states the design: proxima's `Client` keeps one cached connection behind a lock, so N producers serialize on it, while rdkafka feeds one producer handle into a background IO thread, which the file marks as favoring the incumbent (`tools/vsx-arms/benches/kafka_jobs.rs:6-11`). Parity is asserted before timing: the broker handler counted exactly the messages sent, each carrying `hello-kafka` (`tools/vsx-arms/benches/kafka_jobs.rs:10-12`). The rdkafka arm is registered only when it delivers (`tools/vsx-arms/benches/kafka_jobs.rs:294`); in this run it did. The proxima 64 interval is 1.2858 to 1.5921 ms, inside 15% of the middle value.

## Answer table

Absence claims come from `grep -rniE 'compress|sasl|idempot|transaction|consumer.?group|OffsetCommit|OffsetFetch|JoinGroup|FindCoordinator|InitProducerId|snappy|gzip|lz4|zstd|ListOffsets' proxima-kafka/src`. Re-run 2026-12-03, it returned only `proxima-kafka/src/lib.rs:50,56-58`, doc lines that say those features are unimplemented.

| question | proxima-kafka | rdkafka |
|---|---|---|
| API keys | Produce 0, Fetch 1, Metadata 3, ApiVersions 18 (`proxima-kafka/src/wire.rs:34-60`); any other key is `WireError::UnknownApiKey` (`proxima-kafka/src/wire.rs:773-775`) | upstream docs, not verified here |
| API versions | v0 only: `SUPPORTED_API_VERSIONS` is `(key, 0, 0)` for all four (`proxima-kafka/src/wire.rs:70-75`); another version is `WireError::UnsupportedVersion` (`proxima-kafka/src/wire.rs:776-778`, test `proxima-kafka/src/wire.rs:923-932`) | upstream docs, not verified here |
| consumer groups | absent (grep above; `proxima-kafka/src/lib.rs:57-58`) | upstream docs, not verified here |
| offset commit and fetch | absent (grep above); the client has no OffsetCommit, OffsetFetch or ListOffsets request | upstream docs, not verified here |
| compression | absent; `record_set` is an opaque `Bytes` blob, never parsed (`proxima-kafka/src/lib.rs:47-57`) | upstream docs, not verified here |
| SASL | absent (grep above); `KafkaClientConfig` holds `host`, `port`, `client_id` only, and `client_id` is "not authentication" (`proxima-kafka/src/client/config.rs:34-52`) | upstream docs, not verified here |
| TLS | no TLS code in the crate: a case-insensitive search of `proxima-kafka/src` for tls and ssl hits two doc lines about a pluggable transport (`proxima-kafka/src/lib.rs:16`, `proxima-kafka/src/client/pipe.rs:3`); the caller supplies a TLS-wrapped `StreamUpstream` | upstream docs, not verified here |
| idempotent producer, transactions | absent (grep above; `proxima-kafka/src/lib.rs:50,57`) | upstream docs, not verified here |
| client surface | async `KafkaClientUpstream::{produce, fetch}` (`proxima-kafka/src/client/pipe.rs:85,102`); Metadata only through `request_of(ApiKey::Metadata, ..)` (`proxima-kafka/src/client/pipe.rs:189-193`); blocking `KafkaClient::{connect, produce, fetch}` (`proxima-kafka/src/client/blocking.rs:26,38,52`) | upstream docs, not verified here |
| handshake | `ClientSession` sends `ApiVersions` first and fails the connect on a non-zero error code (`proxima-kafka/src/client/session.rs:147-165`) | upstream docs, not verified here |
| server side | `KafkaBroker`: in-memory per-topic-partition log, offsets address a batch not a record, Fetch long-poll (`proxima-kafka/src/broker.rs:21,93`); mounted as `KafkaAnyProtocol` (`proxima-kafka/src/any_protocol.rs:115`) | not a broker library |
| config | one type is bon builder, serde shape and `KAFKA_CLIENT_*` env (`proxima-kafka/src/client/config.rs:29-34`) | upstream docs, not verified here |
| `no_std` | `wire` is `no_std` + alloc; the `proxima-kafka-bare` cell of `scripts/thumbv7m-cliff-gate.sh` is claimed to prove it (`proxima-kafka/src/lib.rs:60-65`); not run here | upstream docs, not verified here |

## Measured

Fresh-run table. Every number comes from one run at commit `930bb0fcb18` on `i7-9700K 8 cores, Linux 7.3.5-zen1`, dated in each row; no number from an earlier run is carried on this page. Time rows, criterion interval midpoint; lower is better. `B` is `proxima-protocols/benches/bench_kafka.rs`.

The incumbent arm is one of two kinds, named per row. `kafka_protocol` is the crate `kafka-protocol` 0.17.0, `kafka_protocol::messages::RequestHeader::decode` (`B:160-194`). `parity` is a hand-written parser in the same file, not an incumbent. The file header says `kafka_header_parse` favours the incumbent, because the incumbent decodes to an owned `RequestHeader` and the delta includes scope reduction (`B:29-32`). Nothing exercises rdkafka, a produce round trip or a broker.

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `kafka_peek_size/proxima` (`B:125`) / `kafka_peek_size/parity` (`B:131`; hand-rolled parser) | 830.89 ps | 827.99 ps | 1.00 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `kafka_frame_parse/proxima` (`B:145`) / `kafka_frame_parse/parity` (`B:151`; hand-rolled parser) | 1.0502 ns | 1.0881 ns | 0.97 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `kafka_header_parse/proxima` (`B:170`) / `kafka_header_parse/parity` (`B:176`; hand-rolled parser) | 2.4898 ns | 2.0719 ns | 1.20 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `kafka_header_parse/proxima` (`B:170`) / `kafka_header_parse/kafka_protocol` (`B:185`; crate `kafka-protocol` 0.17.0) | 2.4898 ns | 30.122 ns | 0.08 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

4 rows.

```
cargo bench -p proxima-protocols --bench bench_kafka --features kafka
```

`required-features = ["kafka"]` is at `proxima-protocols/Cargo.toml:425`; the `[[bench]]` entry is `:422-425`, and `kafka = ["dep:thiserror"]` is at `:87`.

## Run it

Run from the repo root.

| target | command |
|---|---|
| codec arms above | `cargo bench -p proxima-protocols --bench bench_kafka --features kafka` (`proxima-protocols/Cargo.toml:422-425`) |

Criterion output lands in `target/criterion/`.

## Gaps

| missing bench or arm | what closes it |
|---|---|
| an rdkafka arm for produce and consume | only the connection-sharing job has an rdkafka arm (`tools/vsx-arms/benches/kafka_jobs.rs:295`); the produce and consume rows compare against the `kafka-protocol` codec, not rdkafka |
| a produce or fetch body codec arm at the same API version | the produce and consume rows run proxima at v0 and `kafka-protocol` at v3 and v4 (`proxima-protocols/benches/bench_kafka.rs:216-218`); no row compares both at one version |
| versions above v0, consumer groups, offset commit, compression, SASL, TLS, idempotence, transactions | not implemented; port the feature, then add the arm |
| rdkafka feature list and versions | upstream docs; nothing local |

## Where the designs differ

| mechanism | proxima-kafka | rdkafka |
|---|---|---|
| protocol coverage | four request types at v0; record sets are opaque blobs (`proxima-kafka/src/lib.rs:47-58`) | upstream docs, not verified here |
| layering | envelope in `proxima_protocols::kafka`, body codec in `wire`, client and listener on top (`proxima-kafka/src/lib.rs:1-10`) | upstream docs, not verified here |
| client transport | injected `StreamUpstream`; `ClientSession` is bytes in, bytes out (`proxima-kafka/src/client/mod.rs:1-18`) | upstream docs, not verified here |
| broker | in-memory facade, "not a production Kafka broker" (`proxima-kafka/src/lib.rs:36-38`) | not applicable |
