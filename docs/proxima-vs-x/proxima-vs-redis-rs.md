# proxima vs redis-rs

Counterpart: `proxima-redis` (async client `Pipe` and blocking driver under feature `client`; server side under feature `listen`) over the sans-IO RESP2/RESP3 codec in `proxima-protocols::redis`. Incumbent named in the ticket: the `redis` crate (redis-rs). It is not a dependency anywhere in this repo and is not in the cargo registry copy, so every redis-rs fact below is "upstream docs, not verified here". The only Redis crate in the tree is `redis-protocol` 6.0.0 (`./Cargo.lock:5829-5830`; registry copy `<cargo registry src>/index.crates.io-1949cf8c6b5b557f/redis-protocol-6.0.0`, cited as `redis-protocol/`), a codec used as a bench baseline, not a client.

Status: partial. The codec has bench arms against `redis-protocol` and against a hand-rolled parser. No bench, test or log compares the client, pipelining, pub/sub or the server against redis-rs.

Proof redis-rs is absent from the workspace (run 2026-12-20): `grep -n -E '^name = "(redis|redis-async|redis-protocol)"' Cargo.lock` returns only `5829:name = "redis-protocol"`; `git grep -n -E '^[[:space:]]*redis[[:space:]]*=' -- '*Cargo.toml'` returns two lines, `proxima-protocols/Cargo.toml:193:redis = ["link-alloc","dep:memchr"]`, which is the `redis` codec feature, not a dependency, and `tools/vsx-arms/Cargo.toml:49:redis = { version = "1.8.3", features = ["tokio-comp"] }`, the redis-rs bench arm in `vsx-arms`, a crate the workspace excludes at `./Cargo.toml:76`. The redis-protocol baseline is a dev-dependency (`./Cargo.toml:217,458`, `proxima-protocols/Cargo.toml:397`). `proxima-redis/src/client/mod.rs:1-2` says "no `redis` crate".

## Use it

Four jobs people use redis-rs for: send a command, subscribe to a channel, serve the protocol, and share connections. Each job shows proxima's universal front door first (the `Client` or the `Listener`), then the protocol crate's own API, then a Run line and what proxima adds or lacks.

How to read the blocks. Proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation and `///` doc-comment markers are stripped and `// ...` marks lines left out, nothing else is changed. No cargo ran for this page, so none of the commands below was run here; each is the command the file documents, or the `required-features` of its manifest entry.

No redis-rs code appears on this page. The `redis` crate is not in `./Cargo.lock` or the cargo registry copy (`grep -n -E '^name = "redis"$' Cargo.lock` returned no line, run 2026-12-03), so there is no locked copy to quote from, and a snippet written from memory is a claim nothing here can check. The incumbent side of every job below is "upstream docs, not verified here".

### The two front doors

proxima has one client and one listener for every protocol. `Client::builder` (`src/client/handle.rs:188`) starts a client, and a method from `ClientProtocolExt` (`src/client/protocol.rs:25`) names the protocol and the dial target as a DSN, a connection string such as `redis://[user:pass@]host[:port][/db]`. `.redis(dsn)` is the one used here; `.valkey(dsn)` is the same factory under another name. `build()` is lazy, so no socket opens until the first `send()` (`src/client/protocol.rs:22-23`). `Client::call` (`src/client/handle.rs:209`) takes a verb and a path and returns a request builder; `send()` runs it.

The listener side is `Listener::builder()`. `.any()` (`src/listener/handle.rs:232`) accepts every registered protocol on one port, and `.accept(name)` (`src/listener/handle.rs:252`) accepts exactly one. `.redis(handler)` is sugar over the same mechanism: it hands a typed handler to `ListenerBuilder::protocol` (`src/listener/handle.rs:278`), as the module doc says (`src/listener/protocol.rs:6-9`). The builder still wants an HTTP `.handle(pipe)` (`src/listener/handle.rs:225-226`).

### Send a command

The `Client` shape is the same for every protocol: a verb, a path, an optional body. For redis the verb is the command, the body holds the arguments separated by NUL bytes, and the response payload is the raw RESP reply, which the caller decodes with the codec (`src/upstreams/redis.rs:150-155`).

Build the client. This is a doctest; it opens no socket:

```rust
use proxima::{Client, ClientProtocolExt};

let client = Client::builder().redis("redis://localhost:6379").build()?;
```

Source: `client` (`src/client/protocol.rs:141-143`). Run: `cargo test -p proxima-lib --doc --features redis-client`, which runs every doctest that feature set enables (the method is gated on `redis-client`, `src/client/protocol.rs:147-150`).

A `SET` then a `GET` against a real server, from the test that does it:

```rust
let client = crate::Client::builder()
    .redis(&dsn)
    .build()
    .expect("build client");
// SET proxima:e2e ok — args are NUL-delimited in the body
let set_bytes = client
    .call("SET", "/")
    .body(b"proxima:e2e\0ok".as_slice())
    .send()
    .await
    .expect("set")
    .bytes()
    .await
    .expect("set body");
let (set_frame, _) = proxima_redis::parse(&set_bytes).expect("parse set reply");
let set_value = proxima_redis::RespValue::from_frame(&set_frame);
assert_eq!(set_value.as_str(), Some("OK"));
let got_bytes = client
    .call("GET", "/")
    .body("proxima:e2e")
    .send()
    .await
    .expect("get")
    .bytes()
    .await
    .expect("get body");
let (got_frame, _) = proxima_redis::parse(&got_bytes).expect("parse get reply");
proxima_redis::RespValue::from_frame(&got_frame)
    .as_str()
    .map(str::to_string)
```

Source: `client` (`src/upstreams/redis.rs:170-199`); `crate::Client` is how the test spells `proxima::Client`. Run: `REDIS_REAL_HOST=127.0.0.1 REDIS_REAL_PORT=6379 cargo test -p proxima-lib --lib --features redis-client redis_through_client_round_trips_real_server`, against `docker run --rm -p 6379:6379 redis:7` (`proxima-redis/examples/capture_realredis.rs:12-14`). Two traps. With `REDIS_REAL_HOST` unset the test prints a skip line and returns, and cargo counts that as a pass (`src/upstreams/redis.rs:159-165`). And the test is gated on `runtime-prime` (`src/upstreams/redis.rs:156`), which `redis-client` reaches through `http-prime` (`./Cargo.toml:690`), `http-prime-deps` (`./Cargo.toml:663`) and `runtime-prime-inbox-alloc` (`./Cargo.toml:659`).

The protocol crate's own API sits one level down. `RedisClientUpstream` (`proxima-redis/src/client/pipe.rs:36`) takes a transport and a `RedisClientConfig` directly, with no registry and no DSN:

```rust
let config = RedisClientConfig::builder().host(host).port(port).build();
let client = RedisClientUpstream::new(TokioTcpUpstream::new(addr), config);

// SET via NUL-delimited body args (verb in method, args in body).
let set = Request::builder()
    .method(verb::SET)
    .path("")
    .body("proxima:pipe\0world")
    .build()
    .expect("request");
let response = client.call(set).await.expect("set");
assert_eq!(
    decode_reply(&response.payload),
    RespValue::SimpleString("OK".into())
);
```

Source: `RedisClientUpstream` (`proxima-redis/tests/client_pipe_realredis.rs:40-54`); `decode_reply` is the helper at `proxima-redis/tests/client_pipe_realredis.rs:17-21` (`parse`, then `RespValue::from_frame`). Run: `REDIS_REAL_HOST=127.0.0.1 REDIS_REAL_PORT=6379 cargo test -p proxima-redis --features client --test client_pipe_realredis`; the file is gated on feature `client` (`proxima-redis/tests/client_pipe_realredis.rs:7`) and skips the same way when the host is unset (`proxima-redis/tests/client_pipe_realredis.rs:25-34`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `redis_parse_proxima/simple_string` (`proxima-protocols/benches/bench_redis.rs:81`, label `proxima-protocols/benches/bench_redis.rs:64`) / `redis_parse_redis_protocol/simple_string` (`proxima-protocols/benches/bench_redis.rs:218`; crate `redis-protocol`) | decode one simple-string reply from bytes; no socket | 12.193 ns | 54.809 ns | 0.22 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_parse_proxima/error` (`proxima-protocols/benches/bench_redis.rs:81`, label `proxima-protocols/benches/bench_redis.rs:65`) / `redis_parse_redis_protocol/error` (`proxima-protocols/benches/bench_redis.rs:218`; crate `redis-protocol`) | decode one error reply from bytes; no socket | 25.463 ns | 63.499 ns | 0.40 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_parse_proxima/integer` (`proxima-protocols/benches/bench_redis.rs:81`, label `proxima-protocols/benches/bench_redis.rs:66`) / `redis_parse_redis_protocol/integer` (`proxima-protocols/benches/bench_redis.rs:218`; crate `redis-protocol`) | decode one integer reply from bytes; no socket | 14.789 ns | 55.817 ns | 0.26 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_parse_proxima/blob_short` (`proxima-protocols/benches/bench_redis.rs:81`, label `proxima-protocols/benches/bench_redis.rs:67`) / `redis_parse_redis_protocol/blob_short` (`proxima-protocols/benches/bench_redis.rs:218`; crate `redis-protocol`) | decode one short bulk-string reply from bytes; no socket | 17.978 ns | 65.429 ns | 0.27 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_parse_proxima/array_of_blobs` (`proxima-protocols/benches/bench_redis.rs:81`, label `proxima-protocols/benches/bench_redis.rs:69`) / `redis_parse_redis_protocol/array_of_blobs` (`proxima-protocols/benches/bench_redis.rs:218`; crate `redis-protocol`) | decode one array-of-bulk-strings reply from bytes; no socket | 69.445 ns | 227.53 ns | 0.31 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_parse_proxima/blob_1kb` (`proxima-protocols/benches/bench_redis.rs:81`, label `proxima-protocols/benches/bench_redis.rs:72`) / `redis_parse_redis_protocol/blob_1kb` (`proxima-protocols/benches/bench_redis.rs:218`; crate `redis-protocol`) | decode one 1 KB bulk-string reply from bytes; no socket | 35.652 ns | 78.533 ns | 0.45 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

Named part of the job: decode the reply value the client reads back. Encoding the command and the socket are not timed. The incumbent arm is `redis-protocol` 6.0.0, a RESP codec crate, not redis-rs; it decodes the full RESP2/RESP3 spec, so the delta includes a scope difference (`proxima-protocols/benches/bench_redis.rs:292`).

What proxima adds or lacks for this job:

- Adds: the call is protocol-neutral. Only the DSN method and the body convention change per protocol; redis's is verb in the method and NUL-delimited arguments in the payload (`proxima-redis/src/client/pipe.rs:1-9`).
- Adds: Valkey needs no second client; `.valkey(dsn)` lowers to `.redis(dsn)` (`src/client/protocol.rs:253-254`).
- Lacks: typed command methods. There is no `set(key, value)`; a command is a verb string plus a NUL-joined body, and decoding the reply is the caller's job, as the block above shows.

### Subscribe to a channel

Through the `Client`, a subscription would arrive as pushed frames on `Response.stream` (`proxima-redis/src/client/pipe.rs:6-7`). No example or test does that: `grep -rn -E 'call\("(SUBSCRIBE|PSUBSCRIBE|MONITOR)"' --include='*.rs' .` returns 0 lines (run 2026-12-03), and the one example file that sends `SUBSCRIBE` uses a raw socket. So the front door has a named gap here, listed below. The protocol crate's blocking `RedisClient` has a compiled walkthrough. Its second type parameter is a typestate: `subscribe` consumes an `Active` client and returns a `Subscribed` one, on which `command` does not exist, and `unsubscribe_all` goes back (`proxima-redis/src/client/blocking.rs:7-18`).

```rust
let subscriber_stream = TcpStream::connect(bind_addr).expect("connect subscriber");
let active = RedisClient::connect(subscriber_stream, &config).expect("handshake");

// Active -> Subscribed: `subscribe` consumes the Active client and
// returns a `RedisClient<_, Subscribed>` — `.command(..)` is no longer a
// method that exists on the returned value (see the compile_fail
// doctest on `Subscribed`).
let mut subscribed = active.subscribe(&[b"news"]).expect("subscribe");

let publisher_stream = TcpStream::connect(bind_addr).expect("connect publisher");
let mut publisher = RedisClient::connect(publisher_stream, &config).expect("handshake");
let publish_reply = publisher
    .command(&[b"PUBLISH", b"news", b"hi"])
    .expect("publish");
assert_eq!(publish_reply, RespValue::Integer(1));

let pushed = subscribed.next_push().expect("next_push");
assert_eq!(
    pushed,
    RespValue::Array(vec![
        RespValue::BulkString(b"message".to_vec()),
        RespValue::BulkString(b"news".to_vec()),
        RespValue::BulkString(b"hi".to_vec()),
    ])
);

// Subscribed -> Active: `unsubscribe_all` consumes the Subscribed client
// and returns a `RedisClient<_, Active>` — `command` is available again.
let mut active_again = subscribed.unsubscribe_all().expect("unsubscribe_all");
let get_reply = active_again.command(&[b"GET", b"k"]).expect("get");
assert_eq!(get_reply, RespValue::Null);
```

Source: `RedisClient` (`proxima-redis/tests/blocking_client_typestate.rs:116-146`). Run: `cargo test -p proxima-redis --features client,listen --test blocking_client_typestate active_subscribe_next_push_unsubscribe_all_round_trips_through_every_state`. It needs no Redis server: the test starts proxima's own broker in process (`spawn_server`, `proxima-redis/tests/blocking_client_typestate.rs:66-96`). It uses the blocking driver, so it shows the typestate and not the async `Client` path.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `redis_job_subscribe-to-a-channel/proxima` (`proxima-protocols/benches/bench_redis.rs:384-386`; helper `:345-359`) / `redis_job_subscribe-to-a-channel/redis_protocol` (`proxima-protocols/benches/bench_redis.rs:387-389`; helper `:361-375`; crate `redis-protocol`) | decode one pushed pub/sub message (`*3 message news hi`) from the same RESP bytes to an owned (channel, payload) pair; no socket | 139.70 ns | 321.42 ns | 0.435 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 |

Parity is asserted before timing: both arms return `(news, hi)` (`proxima-protocols/benches/bench_redis.rs:379-381`). The incumbent arm is the `redis-protocol` codec, not the redis-rs client, and it decodes the full RESP2/RESP3 spec to owned frames. The low-to-high range of both rows is inside 15% of the middle value.

What proxima adds or lacks for this job:

- Adds: calling `command` on a subscribed client is a compile error, not a runtime reply (`proxima-redis/src/client/blocking.rs:16-18`).
- Lacks: a compiled example of a subscription through the universal `Client`. Missing example: `Client::builder().redis(dsn)` then `call("SUBSCRIBE", ..)` and reading `Response.stream`.

### Serve the protocol

redis-rs is a client library, so there is no redis-rs side of this job. proxima can also be the server. A handler is a `SendPipe`, proxima's one async step type: a request type `In` goes in and `Result<Out, Err>` comes out. For redis `In` is `RedisRequest` and `Out` is `RespValue`. The driver answers `PING`, `SUBSCRIBE` and `PUBLISH` itself, so the handler only sees the commands it must answer (`examples/redis_server.rs:14-16`).

```rust
impl SendPipe for KvStore {
    type In = RedisRequest;
    type Out = RespValue;
    type Err = ProximaError;
// ...
```

Source: `KvStore` (`examples/redis_server.rs:42-45`); the `call` body is a small GET/SET/DEL store, described at `examples/redis_server.rs:32-35`. Mounting it on the universal listener:

```rust
let handler = proxima_redis::into_redis_handle(KvStore::default());
// ...
let server = Listener::builder()
    .redis(handler)
    .bind(addr)
    .handle(proxima::pipe::into_handle(NullHandle))
    .serve()
    .await?;
```

Source: `handler` (`examples/redis_server.rs:147`) and `Listener` (`examples/redis_server.rs:155-160`). Run: `cargo run -p proxima-lib --example redis_server --features redis-listener`; the file header (`examples/redis_server.rs:18`) and the manifest (`./Cargo.toml:1984-1985`) agree. The example drives the server with raw tokio sockets and hand-written RESP, not with `Client`.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `redis_workload_classify_command/proxima` (`proxima-protocols/benches/bench_redis.rs:318`) / `redis_workload_classify_command/redis_protocol` (`proxima-protocols/benches/bench_redis.rs:324`; crate `redis-protocol`; parse plus verb match on `*2 GET foo`) | decode one `*2 GET foo` array and match its verb; no socket | 77.690 ns | 240.00 ns | 0.32 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_parse_proxima/array_of_blobs` (`proxima-protocols/benches/bench_redis.rs:81`, label `proxima-protocols/benches/bench_redis.rs:69`) / `redis_parse_redis_protocol/array_of_blobs` (`proxima-protocols/benches/bench_redis.rs:218`; crate `redis-protocol`) | decode one array-of-bulk-strings value from bytes; no socket | decode one array-of-bulk-strings reply from bytes; no socket | 69.445 ns | 227.53 ns | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

Named part of the job: the listener decodes an inbound command array and picks the verb. The incumbent arm is `redis-protocol` 6.0.0, not redis-rs. The classify row asserts both arms return the same verb (`proxima-protocols/benches/bench_redis.rs:318-324`); the other row decodes an array of bulk strings, the shape of a command. Reply encoding and the handler are not timed.

What proxima adds or lacks for this job:

- Adds: a server at all, with pub/sub brokering in the driver: `RedisBroker` (`proxima-redis/src/broker.rs:66`).
- Gap: `.any()` and `.accept("redis")`. The crate docs say the open listener mounts redis through `.accept("redis")` (`proxima-redis/src/lib.rs:17-19`), but no compiled file calls it: `grep -rn -E 'accept\("(redis|memcached|amqp|kafka)"\)' --include='*.rs' .` returns only doc comments (9 lines, run 2026-12-03). The compiled path is `.redis(handler)`. Missing example: `Listener::builder().accept("redis")` serving one `GET`.

### Share a pool of connections

Gap, no snippet. `RedisClientUpstream` keeps one cached authenticated connection, "pool of one" (`proxima-redis/src/client/pipe.rs:30-34`), and a pub/sub or MONITOR stream consumes it so the next call reconnects. `grep -rn -i pool proxima-redis/src` returns only those doc lines (`proxima-redis/src/client/pipe.rs:31,94`, run 2026-12-03). Missing example: N concurrent callers against one `Client`, with a decision on whether a pool is wanted at all.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `redis_jobs/pool/proxima/1` (`tools/vsx-arms/benches/redis_jobs.rs:74-76`) / `redis_jobs/pool/redis_rs/1` (`tools/vsx-arms/benches/redis_jobs.rs:77-79`) | 1 GET through one client handle against a canned loopback RESP server, wall clock per batch | 38.877 µs | 36.188 µs (range 25.423 to 48.732 µs, wider than ±15%) | 1.07 (proxima slower) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 |
| `redis_jobs/pool/proxima/8` (`tools/vsx-arms/benches/redis_jobs.rs:74-76`) / `redis_jobs/pool/redis_rs/8` (`tools/vsx-arms/benches/redis_jobs.rs:77-79`) | 8 concurrent GETs through one client handle, same server | 203.99 µs | 44.378 µs (range 33.353 to 58.339 µs, wider than ±15%) | 4.60 (proxima slower) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 |
| `redis_jobs/pool/proxima/64` (`tools/vsx-arms/benches/redis_jobs.rs:74-76`) / `redis_jobs/pool/redis_rs/64` (`tools/vsx-arms/benches/redis_jobs.rs:77-79`) | 64 concurrent GETs through one client handle, same server | 1.0094 ms | 95.465 µs | 10.6 (proxima slower) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 |

Proxima is slower at every concurrency, and the gap grows from 1.07 times at 1 caller to 10.6 times at 64. The bench file states the design: proxima's `Client` keeps one cached connection and redis-rs shares one `MultiplexedConnection` across tasks, which the file marks as favoring the incumbent (`tools/vsx-arms/benches/redis_jobs.rs:3-6`). Parity is asserted before timing: both arms read `hello` for every call (`tools/vsx-arms/benches/redis_jobs.rs:6-7`). The incumbent here is the real redis-rs client. Rows 1 and 8 of the incumbent have a wide interval, so read the ratio there as direction only.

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
| no_std tier | codec: `redis = ["link-alloc","dep:memchr"]`, tier-1 no_std + alloc (`proxima-protocols/Cargo.toml:189-193`). `proxima-redis --no-default-features` re-exports the codec only; `client` and `listen` imply `std` (`proxima-redis/src/lib.rs:26-30`, `proxima-redis/Cargo.toml:41-42,47,69`). Gate cell `proxima-redis-bare` (`scripts/_floor-crate-matrix.sh:214`). Not built this session | the baseline codec `redis-protocol` has `std` and `alloc` features (`redis-protocol-6.0.0/Cargo.toml:125-148`); redis-rs: upstream docs, not verified here |

## Measured

Fresh-run table. Every number comes from one run at commit `930bb0fcb18` on `i7-9700K 8 cores, Linux 7.3.5-zen1`, dated in each row; no number from an earlier run is carried on this page. `B` is `proxima-protocols/benches/bench_redis.rs`. The incumbent arm is one of two kinds, named per row: `redis-protocol` 6.0.0 (the crate, `redis_protocol::resp3::decode::complete::decode`, `B:292`) or `parity`, a hand-rolled parser for 5 frame types written in the bench file (`B:98-195`), which is not an incumbent crate. `redis-protocol` decodes the full RESP2/RESP3 spec to owned frames, so its arm does more work than proxima's (`B:22-26`). Time rows, criterion interval midpoint in ns; lower is better. Each loop-built row cites the `bench_function` line and the line that names its payload.

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `redis_parse_proxima/simple_string` (`B:81`, label `B:64`) / `redis_parse_parity_baseline/simple_string` (`B:202`; hand-rolled parser) | 12.193 ns | 7.0112 ns | 1.74 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_parse_proxima/error` (`B:81`, label `B:65`) / `redis_parse_parity_baseline/error` (`B:202`; hand-rolled parser) | 25.463 ns | 13.239 ns | 1.92 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_parse_proxima/integer` (`B:81`, label `B:66`) / `redis_parse_parity_baseline/integer` (`B:202`; hand-rolled parser) | 14.789 ns | 11.197 ns | 1.32 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_parse_proxima/blob_short` (`B:81`, label `B:67`) / `redis_parse_parity_baseline/blob_short` (`B:202`; hand-rolled parser) | 17.978 ns | 11.549 ns | 1.56 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_parse_proxima/array_of_blobs` (`B:81`, label `B:69`) / `redis_parse_parity_baseline/array_of_blobs` (`B:202`; hand-rolled parser) | 69.445 ns | 48.327 ns | 1.44 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_parse_proxima/blob_1kb` (`B:81`, label `B:72`) / `redis_parse_parity_baseline/blob_1kb` (`B:202`; hand-rolled parser) | 35.652 ns | 15.540 ns | 2.29 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_parse_proxima/simple_string` (`B:81`, label `B:64`) / `redis_parse_redis_protocol/simple_string` (`B:218`; crate `redis-protocol`) | 12.193 ns | 54.809 ns | 0.22 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_parse_proxima/error` (`B:81`, label `B:65`) / `redis_parse_redis_protocol/error` (`B:218`; crate `redis-protocol`) | 25.463 ns | 63.499 ns | 0.40 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_parse_proxima/integer` (`B:81`, label `B:66`) / `redis_parse_redis_protocol/integer` (`B:218`; crate `redis-protocol`) | 14.789 ns | 55.817 ns | 0.26 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_parse_proxima/blob_short` (`B:81`, label `B:67`) / `redis_parse_redis_protocol/blob_short` (`B:218`; crate `redis-protocol`) | 17.978 ns | 65.429 ns | 0.27 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_parse_proxima/array_of_blobs` (`B:81`, label `B:69`) / `redis_parse_redis_protocol/array_of_blobs` (`B:218`; crate `redis-protocol`) | 69.445 ns | 227.53 ns | 0.31 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_parse_proxima/blob_1kb` (`B:81`, label `B:72`) / `redis_parse_redis_protocol/blob_1kb` (`B:218`; crate `redis-protocol`) | 35.652 ns | 78.533 ns | 0.45 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_workload_classify_command/proxima` (`B:318`) / `redis_workload_classify_command/redis_protocol` (`B:324`; crate `redis-protocol`; parse plus verb match on `*2 GET foo`) | 77.690 ns | 240.00 ns | 0.32 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_round_trip_proxima/simple_string` (`B:245`, label `B:233`) / no incumbent arm | 24.124 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_round_trip_proxima/integer` (`B:245`, label `B:234`) / no incumbent arm | 31.025 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_round_trip_proxima/blob_short` (`B:245`, label `B:235`) / no incumbent arm | 40.867 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `redis_round_trip_proxima/array_of_blobs` (`B:245`, label `B:237`) / no incumbent arm | 157.96 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

17 rows. None of them measures client or server throughput.

```
cargo bench -p proxima-protocols --bench bench_redis --features redis
```

`required-features = ["redis"]` is at `proxima-protocols/Cargo.toml:586`; the `[[bench]]` entry is `:583-586`.

## Run it

Run from the repo root.

| target | command |
|---|---|
| codec arms above | `cargo bench -p proxima-protocols --bench bench_redis --features redis` (`proxima-protocols/Cargo.toml:583-586`) |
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
