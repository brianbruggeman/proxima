# proxima vs rdkafka

Counterpart: `proxima-kafka`, a facade over a sans-IO v0 Produce/Fetch/Metadata/ApiVersions body codec: an async client pipe (`KafkaClientUpstream`), a blocking driver (`KafkaClient`) and a listener-side in-memory broker facade (`proxima-kafka/src/lib.rs:1-39`). Incumbent: rdkafka. No copy of rdkafka, and no Kafka client crate of any kind, is in `<cargo registry src>/*/`, `Cargo.lock` or any `Cargo.toml` (grep, below). Every rdkafka fact is "upstream docs, not verified here", including the claim that it binds a C library.

Status: not measured. No client-vs-client arm exists. The one incumbent arm is a header decode against the `kafka-protocol` wire crate, which is not a client.

What hurts first: proxima-kafka speaks API version 0 of four requests and nothing else (`proxima-kafka/src/wire.rs:70-75`). It has no consumer groups, offset commit, compression, SASL, TLS, idempotent producer or transactions. It does not replace an rdkafka producer or consumer.

Dependency grep, run 2026-12-03: `grep -rniE 'rdkafka|lapin|rumqtt|hickory-(resolver|client|server|net)|trust-dns' --include=Cargo.toml --include=Cargo.lock .` (excluding `.wt/`, `target/`, `.claude/`) matches nothing. The codec crates are different: `kafka-protocol` 0.17.0 is a dev-dependency of `proxima-protocols` (`proxima-protocols/Cargo.toml:367`, pin `./Cargo.toml:188`, `./Cargo.lock:2719-2720`), and its registry copy exists. It is a wire crate, not a client.

## Answer table

Absence claims come from `grep -rniE 'compress|sasl|idempot|transaction|consumer.?group|OffsetCommit|OffsetFetch|JoinGroup|FindCoordinator|InitProducerId|snappy|gzip|lz4|zstd|ListOffsets' proxima-kafka/src`. Re-run 2026-12-03, it returned only `proxima-kafka/src/lib.rs:50,56-58`, doc lines that say those features are unimplemented.

| question | proxima-kafka | rdkafka |
|---|---|---|
| API keys | Produce 0, Fetch 1, Metadata 3, ApiVersions 18 (`proxima-kafka/src/wire.rs:34-60`); any other key is `WireError::UnknownApiKey` (`proxima-kafka/src/wire.rs:763-765`) | upstream docs, not verified here |
| API versions | v0 only: `SUPPORTED_API_VERSIONS` is `(key, 0, 0)` for all four (`proxima-kafka/src/wire.rs:70-75`); another version is `WireError::UnsupportedVersion` (`proxima-kafka/src/wire.rs:766-768`, test `proxima-kafka/src/wire.rs:913-922`) | upstream docs, not verified here |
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

Fresh-run table. Every value cell reads `rerun pending` until the separate bench-rerun ticket fills it from a run at a known commit, with date, machine and commit hash; no number from an earlier run is carried on this page. Time rows, criterion interval midpoint; lower is better. `B` is `proxima-protocols/benches/bench_kafka.rs`.

The incumbent arm is one of two kinds, named per row. `kafka_protocol` is the crate `kafka-protocol` 0.17.0, `kafka_protocol::messages::RequestHeader::decode` (`B:160-194`). `parity` is a hand-written parser in the same file, not an incumbent. The file header says `kafka_header_parse` favours the incumbent, because the incumbent decodes to an owned `RequestHeader` and the delta includes scope reduction (`B:29-32`). Nothing exercises rdkafka, a produce round trip or a broker.

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `kafka_peek_size/proxima` (`B:125`) / `kafka_peek_size/parity` (`B:131`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `kafka_frame_parse/proxima` (`B:145`) / `kafka_frame_parse/parity` (`B:151`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `kafka_header_parse/proxima` (`B:170`) / `kafka_header_parse/parity` (`B:176`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `kafka_header_parse/proxima` (`B:170`) / `kafka_header_parse/kafka_protocol` (`B:185`; crate `kafka-protocol` 0.17.0) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |

4 rows.

```
cargo bench -p proxima-protocols --bench bench_kafka --features kafka
```

`required-features = ["kafka"]` is at `proxima-protocols/Cargo.toml:423`; the `[[bench]]` entry is `:420-423`, and `kafka = ["dep:thiserror"]` is at `:87`.

## Run it

Run from the repo root.

| target | command |
|---|---|
| codec arms above | `cargo bench -p proxima-protocols --bench bench_kafka --features kafka` (`proxima-protocols/Cargo.toml:420-423`) |

Criterion output lands in `target/criterion/`.

## Gaps

| missing bench or arm | what closes it |
|---|---|
| any rdkafka arm | an rdkafka dev-dependency and a produce/fetch round-trip bench against `KafkaBroker`; neither exists |
| a produce or fetch body codec arm | the benches cover the length prefix, the frame and the request header only; no bench decodes a Produce or Fetch body against `kafka-protocol` |
| versions above v0, consumer groups, offset commit, compression, SASL, TLS, idempotence, transactions | not implemented; port the feature, then add the arm |
| rdkafka feature list and versions | upstream docs; nothing local |

## Where the designs differ

| mechanism | proxima-kafka | rdkafka |
|---|---|---|
| protocol coverage | four request types at v0; record sets are opaque blobs (`proxima-kafka/src/lib.rs:47-58`) | upstream docs, not verified here |
| layering | envelope in `proxima_protocols::kafka`, body codec in `wire`, client and listener on top (`proxima-kafka/src/lib.rs:1-10`) | upstream docs, not verified here |
| client transport | injected `StreamUpstream`; `ClientSession` is bytes in, bytes out (`proxima-kafka/src/client/mod.rs:1-18`) | upstream docs, not verified here |
| broker | in-memory facade, "not a production Kafka broker" (`proxima-kafka/src/lib.rs:36-38`) | not applicable |
