# proxima vs lapin

Counterpart: `proxima-amqp`, an AMQP 0-9-1 client pipe (`AmqpClientUpstream`), a blocking driver (`AmqpClient`) and a listener-side broker (`AmqpBroker`, mounted as `AmqpAnyProtocol`), built on a sans-IO frame envelope in `proxima_protocols::amqp` (`proxima-amqp/src/lib.rs:1-22`). Incumbent: lapin. No copy of lapin is in `<cargo registry src>/*/`, `Cargo.lock` or any `Cargo.toml` (`grep -rniE 'rdkafka|lapin|rumqtt|hickory-(resolver|client|server|net)|trust-dns' --include=Cargo.toml --include=Cargo.lock .`, excluding `.wt/`, `target/`, `.claude/`, matches nothing, run 2026-12-03). Every lapin fact is "upstream docs, not verified here".

Status: partial. A codec-level comparison exists against `amq-protocol` 7.2.3 (`./Cargo.lock:100-101`), a wire crate. The bench file's own comment says lapin uses it (`bench_amqp.rs:211-213`); not verified here. No client-vs-client or broker round-trip arm exists. `amq-protocol` is a dev-dependency of `proxima-protocols` (`proxima-protocols/Cargo.toml:363`, pin `./Cargo.toml:133`), so "no incumbent is a dependency" is true of lapin only.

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

Fresh-run table. Every value cell reads `rerun pending` until the separate bench-rerun ticket fills it from a run at a known commit, with date, machine and commit hash; no number from an earlier run is carried on this page. Time rows, criterion interval midpoint; lower is better. `B` is `proxima-protocols/benches/bench_amqp.rs`.

The incumbent arm is one of two kinds, named per row. `amq_protocol` is the crate `amq-protocol` 7.2.3, `amq_protocol::frame::parse_frame` (`B:210-263`). `parity` is a hand-rolled parser written in the same file (`ParityFrame`, `B:33`), not an incumbent. The `amq_protocol` arm parses method arguments into typed values while proxima leaves them as borrowed slices, so the bench file calls it scope-mismatched (`B:211-216`). The classify row asserts both arms return the same class id before timing (`B:318`).

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `amqp_method/proxima` (`B:147`) / `amqp_method/parity` (`B:153`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `amqp_body/proxima` (`B:167`) / `amqp_body/parity` (`B:177`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `amqp_heartbeat/proxima` (`B:195`) / `amqp_heartbeat/parity` (`B:201`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `amqp_real/proxima_method` (`B:223`) / `amqp_real/amq_protocol_method` (`B:229`; crate `amq-protocol` 7.2.3) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `amqp_real/proxima_body` (`B:236`) / `amqp_real/amq_protocol_body` (`B:242`; crate `amq-protocol` 7.2.3) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `amqp_real/proxima_heartbeat` (`B:249`) / `amqp_real/amq_protocol_heartbeat` (`B:255`; crate `amq-protocol` 7.2.3) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `amqp_workload_classify_method/proxima` (`B:320`) / `amqp_workload_classify_method/amq_protocol` (`B:326`; crate `amq-protocol` 7.2.3) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |

7 rows.

```
cargo bench -p proxima-protocols --bench bench_amqp --features amqp
```

`required-features = ["amqp"]` is at `proxima-protocols/Cargo.toml:418`; the `[[bench]]` entry is `:415-418`, and `amqp = ["dep:thiserror"]` is at `:85`.

## Run it

Run from the repo root.

| target | command |
|---|---|
| codec arms above | `cargo bench -p proxima-protocols --bench bench_amqp --features amqp` (`proxima-protocols/Cargo.toml:415-418`) |

Criterion output lands in `target/criterion/`.

## Gaps

| missing bench or arm | what closes it |
|---|---|
| any lapin arm: connect, declare, publish, consume round trip | a lapin dev-dependency and a bench against `AmqpBroker`; neither exists. proxima's client cannot declare a queue, so the round trip needs the client extended first |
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
