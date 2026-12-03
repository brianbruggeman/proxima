# proxima vs redis-rs

Counterpart: `proxima-redis` (async client `Pipe` and blocking driver under feature `client`; server side under feature `listen`) over the sans-IO RESP2/RESP3 codec in `proxima-protocols::redis`. Incumbent named in the ticket: the `redis` crate (redis-rs). It is not a dependency anywhere in this repo and is not in the cargo registry copy, so every redis-rs fact below is "upstream docs, not verified here". The only Redis crate in the tree is `redis-protocol` 6.0.0 (`./Cargo.lock:5814-5815`; registry copy `<cargo registry src>/index.crates.io-1949cf8c6b5b557f/redis-protocol-6.0.0`, cited as `redis-protocol/`), a codec used as a bench baseline, not a client.

Status: partial. The codec has bench arms against `redis-protocol` and against a hand-rolled parser. No bench, test or log compares the client, pipelining, pub/sub or the server against redis-rs.

Proof redis-rs is absent (run 2026-12-03): `grep -n -E '^name = "(redis|redis-async|redis-protocol)"' Cargo.lock` returns only `5803:name = "redis-protocol"`; `grep -rn -E '^\s*redis\s*=' --include=Cargo.toml . --exclude-dir=.wt --exclude-dir=target` returns only `proxima-protocols/Cargo.toml:191`, which is the `redis` codec feature, not a dependency. The redis-protocol baseline is a dev-dependency (`./Cargo.toml:217,458`, `proxima-protocols/Cargo.toml:382`). `proxima-redis/src/client/mod.rs:1-2` says "no `redis` crate".

## Answer table

| question | proxima | redis-rs |
|---|---|---|
| RESP versions | RESP2 and RESP3, 15 type tags in one `Frame` enum (`proxima-protocols/src/redis/mod.rs:16-30,62`); the client sends `HELLO 3` when `resp3` is true and plain `AUTH` on RESP2 (`proxima-redis/src/client/config.rs:23-30`, `:72-77`, `proxima-redis/src/client/session.rs:98-100`); streamed `$?`/`*?` aggregates are rejected as malformed (`proxima-protocols/src/redis/mod.rs:32-34`) | upstream docs, not verified here |
| pipelining, client | none: `ClientSession::submit` errors while a reply is pending (`proxima-redis/src/client/session.rs:163-166`); the async `RedisClientUpstream` holds one `Mutex` over its one cached connection for each exchange (`proxima-redis/src/client/pipe.rs:39,76`) | upstream docs, not verified here |
| pipelining, server | yes: every already-buffered command is read and answered in request order, one at a time (`proxima-redis/src/connection.rs:14-18,400-402`) | n/a, client library |
| pub/sub | client: `subscribe` (`proxima-redis/src/client/blocking.rs:186`), `psubscribe` (`:207`), `ssubscribe` (`:230`); typestate `Active` to `Subscribed` makes `command` on a subscribed client a compile error (`:7-18`); the async path streams pushed frames through `Response.stream` (`proxima-redis/src/client/pipe.rs:6-7`). Server: `RedisBroker` with exact, pattern and shard channels (`proxima-redis/src/broker.rs:66,170,196`) | upstream docs, not verified here |
| cluster | not implemented: `grep -rIn -i -E 'cluster\|sentinel' proxima-redis proxima-protocols/src/redis` returns nothing (re-run 2026-12-03, 0 matches) | upstream docs, not verified here |
| sentinel | not implemented, same grep | upstream docs, not verified here |
| TLS | client: `rediss://` is rejected with `RedisConfigError::Tls`, never downgraded (`proxima-redis/src/client/config.rs:93-99,167-168`); the caller may supply a TLS-wrapped transport (`proxima-redis/src/client/pipe.rs:3`). Server: the connection pipe carries no TLS state; TLS is the generic `Listener::builder().tls(config)` decorator (`proxima-redis/src/pipe.rs:11-15`) | upstream docs, not verified here |
| connection pooling | none: one cached authenticated connection, "pool of one" (`proxima-redis/src/client/pipe.rs:30-39`); a pub/sub or MONITOR stream consumes it and the next call reconnects (`:33-35`) | upstream docs, not verified here |
| config | `RedisClientConfig` is the bon builder, the serde shape and the `REDIS_CLIENT_*` env surface in one type (`proxima-redis/src/client/config.rs:1-4`, `:35-37`); fields host, port, username, password, db, resp3 (`:42-77`); DSN `redis://[username[:password]@]host[:port][/db]` (`:87,97`) | upstream docs, not verified here |
| server side | yes, feature `listen`: `serve_connection` (`proxima-redis/src/connection.rs:408`), `RedisBroker`, `RedisAnyProtocol` mounting into `Listener::builder().accept("redis")` (`proxima-redis/src/lib.rs:15-24`) | none, client library |
| no_std tier | codec: `redis = ["link-alloc","dep:memchr"]`, tier-1 no_std + alloc (`proxima-protocols/Cargo.toml:187-191`). `proxima-redis --no-default-features` re-exports the codec only; `client` and `listen` imply `std` (`proxima-redis/src/lib.rs:26-30`, `proxima-redis/Cargo.toml:41-42,47,69`). Gate cell `proxima-redis-bare` (`scripts/_floor-crate-matrix.sh:214`). Not built this session | the baseline codec `redis-protocol` has `std` and `alloc` features (`redis-protocol-6.0.0/Cargo.toml:125-148`); redis-rs: upstream docs, not verified here |

## Measured

Fresh-run table. Every value cell reads `rerun pending` until the separate bench-rerun ticket fills it from a run at a known commit, with date, machine and commit hash; no number from an earlier run is carried on this page. `B` is `proxima-protocols/benches/bench_redis.rs`. The incumbent arm is one of two kinds, named per row: `redis-protocol` 6.0.0 (the crate, `redis_protocol::resp3::decode::complete::decode`, `B:292`) or `parity`, a hand-rolled parser for 5 frame types written in the bench file (`B:98-195`), which is not an incumbent crate. `redis-protocol` decodes the full RESP2/RESP3 spec to owned frames, so its arm does more work than proxima's (`B:22-26`). Time rows, criterion interval midpoint in ns; lower is better. Each loop-built row cites the `bench_function` line and the line that names its payload.

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `redis_parse_proxima/simple_string` (`B:81`, label `B:64`) / `redis_parse_parity_baseline/simple_string` (`B:202`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `redis_parse_proxima/error` (`B:81`, label `B:65`) / `redis_parse_parity_baseline/error` (`B:202`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `redis_parse_proxima/integer` (`B:81`, label `B:66`) / `redis_parse_parity_baseline/integer` (`B:202`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `redis_parse_proxima/blob_short` (`B:81`, label `B:67`) / `redis_parse_parity_baseline/blob_short` (`B:202`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `redis_parse_proxima/array_of_blobs` (`B:81`, label `B:69`) / `redis_parse_parity_baseline/array_of_blobs` (`B:202`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `redis_parse_proxima/blob_1kb` (`B:81`, label `B:72`) / `redis_parse_parity_baseline/blob_1kb` (`B:202`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `redis_parse_proxima/simple_string` (`B:81`, label `B:64`) / `redis_parse_redis_protocol/simple_string` (`B:218`; crate `redis-protocol`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `redis_parse_proxima/error` (`B:81`, label `B:65`) / `redis_parse_redis_protocol/error` (`B:218`; crate `redis-protocol`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `redis_parse_proxima/integer` (`B:81`, label `B:66`) / `redis_parse_redis_protocol/integer` (`B:218`; crate `redis-protocol`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `redis_parse_proxima/blob_short` (`B:81`, label `B:67`) / `redis_parse_redis_protocol/blob_short` (`B:218`; crate `redis-protocol`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `redis_parse_proxima/array_of_blobs` (`B:81`, label `B:69`) / `redis_parse_redis_protocol/array_of_blobs` (`B:218`; crate `redis-protocol`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `redis_parse_proxima/blob_1kb` (`B:81`, label `B:72`) / `redis_parse_redis_protocol/blob_1kb` (`B:218`; crate `redis-protocol`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `redis_workload_classify_command/proxima` (`B:318`) / `redis_workload_classify_command/redis_protocol` (`B:324`; crate `redis-protocol`; parse plus verb match on `*2 GET foo`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `redis_round_trip_proxima/simple_string` (`B:245`, label `B:233`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `redis_round_trip_proxima/integer` (`B:245`, label `B:234`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `redis_round_trip_proxima/blob_short` (`B:245`, label `B:235`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `redis_round_trip_proxima/array_of_blobs` (`B:245`, label `B:237`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |

17 rows. None of them measures client or server throughput.

```
cargo bench -p proxima-protocols --bench bench_redis --features redis
```

`required-features = ["redis"]` is at `proxima-protocols/Cargo.toml:567`; the `[[bench]]` entry is `:564-567`.

## Run it

Run from the repo root.

| target | command |
|---|---|
| codec arms above | `cargo bench -p proxima-protocols --bench bench_redis --features redis` (`proxima-protocols/Cargo.toml:564-567`) |
| no-server proof gate | `bash scripts/proxima-redis-gate.sh` (runs `cargo nextest`, `scripts/proxima-redis-gate.sh:34-45`) |
| capture real server bytes with proxima's own client | `REDIS_REAL_HOST=127.0.0.1 REDIS_REAL_PORT=6379 cargo run -p proxima-redis --features client --example capture_realredis` against `docker run --rm -p 6379:6379 redis:7` (`proxima-redis/Cargo.toml:104-106`, `examples/capture_realredis.rs:12-15`) |

## Gaps

| missing bench or arm | what closes it |
|---|---|
| any measurement against the `redis` crate: command latency, throughput, a pipelined batch | a new bench in `proxima-redis` with `redis` as a dev-dependency, both clients against one local Redis or Valkey; none exists |
| pub/sub fan-out against redis-rs | same bench, with one publisher and N subscribers; none exists |
| server-side arm: proxima's `RedisBroker` against a real Redis under the same client load | a harness driving both servers with one client; none exists |
| cluster, sentinel, client pipelining, pooling, `rediss://` | not implemented; each needs a decision before a bench makes sense |
| redis-rs feature rows | fetch `redis` into the registry and cite its `Cargo.toml` |

## Where the designs differ

| mechanism | proxima | redis-rs |
|---|---|---|
| protocol state | `ClientSession` is a sans-IO FSM: bytes in (`feed`), bytes out (`take_outbound`), `advance()` returns `Send`, `Recv`, `Ready` or `Complete` (`proxima-redis/src/client/session.rs:1-14,51`); the blocking, async and `proxima::Client` drivers all wrap it | upstream docs, not verified here |
| transport | injected: `RedisClientUpstream<U: StreamUpstream>` (`proxima-redis/src/client/pipe.rs:36`) and `RedisClient<S>` over `std::io::Read + Write` (`proxima-redis/src/client/blocking.rs:50`) | upstream docs, not verified here |
| decode output | `Frame<'a>` borrows the caller's buffer; scalars allocate nothing, aggregates allocate one `Vec` (`proxima-protocols/src/redis/mod.rs:54-60`); `RespValue::from_frame` makes an owned copy | the `redis-protocol` arm decodes to an owned `OwnedFrame` (`bench_redis.rs:292-299`) |
| one codec, both roles | the client session imports `parse` and `encode_command` from the codec (`proxima-redis/src/client/session.rs:20`) and the server driver is built over the same `proxima_protocols::redis` module (`proxima-redis/src/connection.rs:2,11`) | client library only |
| secrets | password copied into a `Zeroizing` buffer (`proxima-redis/src/client/session.rs:18,91`); `password` flagged `sensitive` (`proxima-redis/src/client/config.rs:61`) | upstream docs, not verified here |
