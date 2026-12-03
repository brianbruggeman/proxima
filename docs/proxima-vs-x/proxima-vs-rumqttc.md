# proxima vs rumqttc

Counterpart: `proxima-mqtt`, an MQTT v3.1.1 facade over the sans-IO codec in `proxima_protocols::mqtt`: an async client pipe (`MqttClientUpstream`) driving a sans-IO `ClientSession`, and a listener-side pub/sub broker (`MqttBroker`, mounted as `MqttAnyProtocol`) (`proxima-mqtt/src/lib.rs:1-23`). Incumbent: rumqttc. No copy of rumqttc is in `<cargo registry src>/*/`, `Cargo.lock` or any `Cargo.toml` (`grep -rniE 'rdkafka|lapin|rumqtt|hickory-(resolver|client|server|net)|trust-dns' --include=Cargo.toml --include=Cargo.lock .`, excluding `.wt/`, `target/`, `.claude/`, matches nothing, run 2026-12-03). Every rumqttc fact is "upstream docs, not verified here".

Status: partial. The bench compares parsers, not clients. Its incumbent crate arm is `mqttbytes` 0.6.0 (`./Cargo.lock:3077-3078`, a dev-dependency at `proxima-protocols/Cargo.toml:368`, pin `./Cargo.toml:194`). Its registry manifest says "MQTT 4/5 serialization and deserialization" and names the repository `github.com/bytebeamio/rumqtt` (`mqttbytes-0.6.0/Cargo.toml:17,22`). Whether rumqttc embeds this crate is upstream docs, not verified here. `proxima-protocols/src/mqtt/mod.rs:16` names `rumqttd` and `ntex-mqtt` as reference crates; the bench uses neither.

The functional gap is larger than any parser delta: proxima-mqtt is v3.1.1 only, has no will, no retained storage, no QoS 2 publish from its client, and its broker delivers every message at QoS 0.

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

Fresh-run table. Every value cell reads `rerun pending` until the separate bench-rerun ticket fills it from a run at a known commit, with date, machine and commit hash; no number from an earlier run is carried on this page. Time rows, criterion interval midpoint; lower is better. `B` is `proxima-protocols/benches/bench_mqtt.rs`.

The incumbent arm is one of two kinds, named per row. `mqttbytes` is the crate `mqttbytes` 0.6.0, `mqttbytes::v4::read` on a `BytesMut` cursor (`B:289-345`); it allocates owned typed packets, so the file header calls its rows incumbent-favouring and the delta includes a scope difference (`B:15-28`). `parity` is a hand-rolled parser written in the same file (`ParityPacket`, `B:42`), not an incumbent. The route row asserts both arms return the same answer before timing (`B:393`).

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `mqtt_publish_qos0/proxima` (`B:222`) / `mqtt_publish_qos0/parity` (`B:234`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `mqtt_publish_qos1/proxima` (`B:254`) / `mqtt_publish_qos1/parity` (`B:260`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `mqtt_connect/proxima` (`B:274`) / `mqtt_connect/parity` (`B:280`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `mqtt_real/proxima_publish_qos0` (`B:301`) / `mqtt_real/mqttbytes_publish_qos0` (`B:307`; crate `mqttbytes` 0.6.0) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `mqtt_real/proxima_publish_qos1` (`B:316`) / `mqtt_real/mqttbytes_publish_qos1` (`B:322`; crate `mqttbytes` 0.6.0) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `mqtt_real/proxima_connect` (`B:331`) / `mqtt_real/mqttbytes_connect` (`B:337`; crate `mqttbytes` 0.6.0) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `mqtt_workload_route_publish/proxima` (`B:395`) / `mqtt_workload_route_publish/mqttbytes` (`B:401`; crate `mqttbytes` 0.6.0; route a PUBLISH by topic prefix) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |

7 rows.

```
cargo bench -p proxima-protocols --bench bench_mqtt --features mqtt
```

`required-features = ["mqtt"]` is at `proxima-protocols/Cargo.toml:413`; the `[[bench]]` entry is `:410-413`, and `mqtt = ["link-alloc","dep:thiserror"]` is at `:83`.

## Run it

Run from the repo root.

| target | command |
|---|---|
| codec arms above | `cargo bench -p proxima-protocols --bench bench_mqtt --features mqtt` (`proxima-protocols/Cargo.toml:410-413`) |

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
