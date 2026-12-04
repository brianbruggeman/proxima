# proxima vs memcache clients

Counterpart: `proxima-memcached` (text-protocol async client `Pipe` and blocking driver under feature `client`; server side under feature `listen`) over the sans-IO codec in `proxima-protocols::memcached`. Incumbent: the Rust memcached client crates, for example `memcache`, `async-memcached`, `memcache-async`. Those names are from memory. None is in `Cargo.lock` or in the cargo registry copy (`grep -n -E '^name = "(memcache|memcache-async|async-memcached|memcached)"' Cargo.lock` returns nothing; `ls <cargo registry src>/*/ | grep -i memcache` returns nothing, both run 2026-12-03). Every incumbent fact below is "upstream docs, not verified here", and no version is named because none was read.

Status: not measured against any incumbent crate. Neither bench has an incumbent crate arm. One compares the codec to a hand-rolled parser written in the bench file, the other compares production `own_frame` to a bench-local variant of the same function. `bench_memcached.rs:29-31` states the incumbent list is empty on purpose, and `:23-27` says the client crate it first named is not a parser.

## Use it

Three jobs people use a memcached client crate for: store a value and read it back, serve the protocol, and talk to several servers or keep a pool. The third has no compiled proxima source and is a named gap. Each job shows proxima's universal front door first (the `Client` or the `Listener`), then the protocol crate's own API, then a Run line and what proxima adds or lacks.

How to read the blocks. Proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation and `///` doc-comment markers are stripped and `// ...` marks lines left out, nothing else is changed. No cargo ran for this page, so none of the commands below was run here; each is the command the file documents, or the `required-features` of its manifest entry.

No incumbent code appears on this page. `memcache`, `async-memcached` and `memcache-async` are not in `./Cargo.lock` or the cargo registry copy (the greps are in the opening paragraph; `grep -n -E '^name = "(memcache|memcache-async|async-memcached|memcached)"' Cargo.lock` returned no line again, 2026-12-03), so there is no locked copy to quote, and a snippet written from memory is a claim nothing here can check. The incumbent side of every job below is "upstream docs, not verified here".

### The two front doors

proxima has one client and one listener for every protocol. `Client::builder` (`src/client/handle.rs:188`) starts a client, and a method from `ClientProtocolExt` (`src/client/protocol.rs:25`) names the protocol and the dial target as a DSN, a connection string such as `memcached://host[:port]`. `build()` is lazy, so no socket opens until the first `send()` (`src/client/protocol.rs:22-23`). `Client::call` (`src/client/handle.rs:209`) takes a verb and a path and returns a request builder; `send()` runs it.

```rust
use proxima::{Client, ClientProtocolExt};

let client = Client::builder().memcached("memcached://localhost:11211").build()?;
```

Source: `client` (`src/client/protocol.rs:126-128`), a doctest that opens no socket. Run: `cargo test -p proxima-lib --doc --features memcached-client`, which runs every doctest that feature set enables (the method is gated on `memcached-client`, `src/client/protocol.rs:131-133`).

The listener side is `Listener::builder()`. `.any()` (`src/listener/handle.rs:232`) accepts every registered protocol on one port, and `.accept(name)` (`src/listener/handle.rs:252`) accepts exactly one. `.memcached(handler)` is sugar over the same mechanism: it hands a typed handler to `ListenerBuilder::protocol` (`src/listener/handle.rs:278`), as the module doc says (`src/listener/protocol.rs:6-9`). The builder still wants an HTTP `.handle(pipe)` (`src/listener/handle.rs:225-226`).

### Store a value and read it back

For memcached the verb is the method name and the body is a NUL-delimited list of fields whose order depends on the verb: `SET` is key, flags, exptime and value; `GET` is one or more keys (`proxima-memcached/src/client/pipe.rs:20-23`). The reply is the text-protocol reply as response text.

```rust
let client = Client::builder()
    .memcached(format!("memcached://{bind}"))
    .build()?;
client
    .call("SET", "")
    .body("greeting\x000\x000\x00hello-memcached")
    .send()
    .await?;
let get_response = client.call("GET", "").body("greeting").send().await?;
let get_text = get_response.text().await?;
assert!(get_text.contains("hello-memcached"), "got: {get_text:?}");
```

Source: `client` (`examples/protocol_fleet.rs:122-132`). Here `bind` is a loopback address the example's own proxima listener serves, so this round trip is proxima's client against proxima's server, not against a memcached daemon. `"greeting\x000\x000\x00hello-memcached"` is key `greeting`, flags `0`, exptime `0`, value `hello-memcached`.

Run: `cargo run -p proxima-lib --example protocol_fleet --features "http1-native,memcached-listener,memcached-client,dns-listener,dns-client,kafka-listener,kafka-client,mqtt-listener,mqtt-client,amqp-listener,amqp-client,sync-wrappers"`. The list is the manifest's `required-features` (`./Cargo.toml:1963-1971`). The file header's own Run line (`examples/protocol_fleet.rs:16-17`) omits `sync-wrappers`, so following the header alone leaves a required feature off. The example runs every protocol section in turn, not only memcached.

The protocol crate's own API is one level down. `MemcachedClientUpstream` (`proxima-memcached/src/client/pipe.rs:59`) is the async client `Pipe` that `Client` builds for you; constructing it by hand takes a transport and nothing else:

```rust
use proxima_memcached::MemcachedClientUpstream;
use proxima_net::prime::PrimeTcpUpstream;

let addr = "127.0.0.1:11211".parse().expect("valid socket address");
let transport = PrimeTcpUpstream::new(addr);
let client = MemcachedClientUpstream::new(transport);
# let _ = client;
```

Source: `MemcachedClientUpstream` (`proxima-memcached/src/client/pipe.rs:78-84`). The `# let _ = client;` line is hidden from rustdoc output and is part of the doctest. It never dials: the connection opens on the first call (`proxima-memcached/src/client/pipe.rs:72-75`). Run: `cargo test -p proxima-memcached --features client --doc`.

The blocking driver takes any `std::io::Read + Write` stream and a typed `MemcachedRequest` instead of a verb and a body (`proxima-memcached/src/client/blocking.rs:13`). Its compiled example uses a scripted in-memory stream, so it shows the exact bytes written to the wire and needs no server:

```rust
#[test]
fn command_sends_the_encoded_request_and_parses_the_reply() {
    let stream = ScriptedStream {
        scripted: Cursor::new(b"STORED\r\n".to_vec()),
        written: Vec::new(),
    };
    let mut client = MemcachedClient::new(stream);

    let reply = client
        .command(&MemcachedRequest::Store {
            mode: StoreMode::Set,
            key: Bytes::from_static(b"k"),
            flags: 0,
            exptime: 0,
            value: Bytes::from_static(b"v"),
            noreply: false,
        })
        .expect("command");

    assert_eq!(reply, Reply::Stored);
    assert_eq!(client.stream.written, b"set k 0 0 1\r\nv\r\n");
}
```

Source: `command_sends_the_encoded_request_and_parses_the_reply` (`proxima-memcached/src/client/blocking.rs:118-139`); `ScriptedStream` is the test fixture defined above it in the same module and is private to it. Run: `cargo test -p proxima-memcached --features client --lib command_sends_the_encoded_request_and_parses_the_reply`. No test or example connects `MemcachedClient` to a real socket: `grep -rn -E 'MemcachedClient::(connect|new)' --include='*.rs' .` returns only the two scripted-stream tests at `proxima-memcached/src/client/blocking.rs:124,147` (run 2026-12-03).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `memcached_get/proxima` (`proxima-protocols/benches/bench_memcached.rs:184`) / `memcached_get/parity` (`proxima-protocols/benches/bench_memcached.rs:195`; hand-rolled parser) | parse the request `get mykey\r\n` to a command with borrowed keys; same output on both arms, no socket | 9.0513 ns | 10.373 ns | 0.87 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `memcached_set/proxima` (`proxima-protocols/benches/bench_memcached.rs:213`) / `memcached_set/parity` (`proxima-protocols/benches/bench_memcached.rs:228`; hand-rolled parser) | parse the request `set mykey 0 60 64\r\n<64 bytes>\r\n` to a command with a borrowed value; no socket | 26.599 ns | 31.455 ns | 0.85 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

Named part of the job: parse the text-protocol request the client's `SET` and `GET` put on the wire, as the server side reads it. The comparator is a hand-rolled parser in the bench file, not a memcached client crate; the bench header says no maintained crate exists at this scope (`proxima-protocols/benches/bench_memcached.rs:29-31`). The reply parse and the socket are not timed.

What proxima adds or lacks for this job:

- Adds: one call shape for every protocol; the body table above is the only memcached-specific part.
- Adds: the blocking driver is sans-IO over any `Read + Write`, so a test can script the server's bytes and assert the client's.
- Lacks: the binary protocol. A client hard-coded to it will not interoperate (`proxima-memcached/src/lib.rs:44-50`).
- Lacks: `noreply` through `Client`; the boundary answers every call with a `Response`, so it is reachable only through the sans-IO session and the blocking driver (`proxima-memcached/src/client/pipe.rs:32-36`).

### Serve the protocol

Memcached client crates have no server side, so there is no incumbent side of this job. A handler is a `SendPipe`, proxima's one async step type: a request type `In` goes in and `Result<Out, Err>` comes out. For memcached `In` is `MemcachedRequest` and `Out` is `Reply`.

```rust
impl SendPipe for KvStore {
    type In = MemcachedRequest;
    type Out = Reply;
    type Err = ProximaError;

    async fn call(&self, request: MemcachedRequest) -> Result<Reply, ProximaError> {
// ...
```

Source: `KvStore` (`examples/protocol_fleet.rs:76-79`) and `call` (`examples/protocol_fleet.rs:81`); the body, which stores on `Store` and looks up on `Get`, is `examples/protocol_fleet.rs:82-110`. Mounting it on the universal listener:

```rust
let bind = free_loopback_addr()?;
let server = Listener::builder()
    .bind(bind)
    .tcp()
    .handle(into_handle(NullHttp))
    .memcached(into_memcached_handle(KvStore::default()))
    .serve()
    .await?;
```

Source: `Listener` (`examples/protocol_fleet.rs:113-120`). `NullHttp` answers every HTTP request with 404; it satisfies the `.handle(..)` the builder wants (`examples/protocol_fleet.rs:35-48`). Run: the `protocol_fleet` command above, which serves this listener for the round trip in the previous job.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `memcached_delete/proxima` (`proxima-protocols/benches/bench_memcached.rs:245`) / `memcached_delete/parity` (`proxima-protocols/benches/bench_memcached.rs:255`; hand-rolled parser) | parse the request `delete mykey\r\n` to a command; no socket | 11.699 ns | 16.173 ns | 0.72 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `memcached_own_frame_owned_vec/get_16b` (`proxima-protocols/benches/bench_memcached_frame_ownership.rs:372`, label `proxima-protocols/benches/bench_memcached_frame_ownership.rs:179`) / `memcached_own_frame_zero_copy/get_16b` (`proxima-protocols/benches/bench_memcached_frame_ownership.rs:397`; bench-local variant, not a crate) | own one parsed `get` frame (16-byte key): production `own_frame` copy versus bench-local zero-copy slice | 28.651 ns | 39.456 ns | 0.73 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_own_frame_owned_vec/set_1kb_value` (`proxima-protocols/benches/bench_memcached_frame_ownership.rs:372`, label `proxima-protocols/benches/bench_memcached_frame_ownership.rs:184`) / `memcached_own_frame_zero_copy/set_1kb_value` (`proxima-protocols/benches/bench_memcached_frame_ownership.rs:397`; bench-local variant, not a crate) | own one parsed `set` frame with a 1 KB value; same two variants | 38.977 ns | 36.187 ns | 1.08 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_own_frame_owned_vec/set_8kb_value` (`proxima-protocols/benches/bench_memcached_frame_ownership.rs:372`, label `proxima-protocols/benches/bench_memcached_frame_ownership.rs:189`) / `memcached_own_frame_zero_copy/set_8kb_value` (`proxima-protocols/benches/bench_memcached_frame_ownership.rs:397`; bench-local variant, not a crate) | own one parsed `set` frame with an 8 KB value; same two variants | 39.247 ns | 36.190 ns | 1.08 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_own_frame_owned_vec/set_64kb_value` (`proxima-protocols/benches/bench_memcached_frame_ownership.rs:372`, label `proxima-protocols/benches/bench_memcached_frame_ownership.rs:194`) / `memcached_own_frame_zero_copy/set_64kb_value` (`proxima-protocols/benches/bench_memcached_frame_ownership.rs:397`; bench-local variant, not a crate) | own one parsed `set` frame with a 64 KB value; same two variants | 38.819 ns | 36.685 ns | 1.06 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_own_frame_owned_vec/multiget_20keys` (`proxima-protocols/benches/bench_memcached_frame_ownership.rs:372`, label `proxima-protocols/benches/bench_memcached_frame_ownership.rs:199`) / `memcached_own_frame_zero_copy/multiget_20keys` (`proxima-protocols/benches/bench_memcached_frame_ownership.rs:397`; bench-local variant, not a crate) | own one parsed 20-key multiget frame; same two variants | 28.774 ns | 360.39 ns | 0.08 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_own_frame_owned_vec/malformed_unknown_verb` (`proxima-protocols/benches/bench_memcached_frame_ownership.rs:372`, label `proxima-protocols/benches/bench_memcached_frame_ownership.rs:204`) / `memcached_own_frame_zero_copy/malformed_unknown_verb` (`proxima-protocols/benches/bench_memcached_frame_ownership.rs:397`; bench-local variant, not a crate) | own the frame of a rejected unknown-verb request; same two variants | 17.114 ns | 17.576 ns | 0.97 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_own_frame_owned_vec/malformed_oversized` (`proxima-protocols/benches/bench_memcached_frame_ownership.rs:372`, label `proxima-protocols/benches/bench_memcached_frame_ownership.rs:209`) / `memcached_own_frame_zero_copy/malformed_oversized` (`proxima-protocols/benches/bench_memcached_frame_ownership.rs:397`; bench-local variant, not a crate) | own the frame of a rejected oversized request; same two variants | 17.471 ns | 17.328 ns | 1.01 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |

Named parts of the job: parse an inbound delete request, and lift a parsed frame into an owned value (`own_frame`) as the framed listener does. The comparator is a hand-rolled parser or a bench-local counterfactual (`Bytes::slice_ref` instead of `.to_vec()`), never a crate. The `memcached_parse_frame` and `memcached_frame_end_to_end` rows have no second arm and are in Measured.

What proxima adds or lacks for this job:

- Adds: a server at all, where `quit` and a protocol violation close the connection and an admission-shed reply keeps it serving (`proxima-memcached/src/framed_app.rs:7-12`).
- Gap: `.any()` and `.accept("memcached")`. The crate docs say the open listener mounts memcached through `.accept("memcached")` (`proxima-memcached/src/lib.rs:15-19`), but no compiled file calls it: `grep -rn -E 'accept\("(redis|memcached|amqp|kafka)"\)' --include='*.rs' .` returns only doc comments (9 lines, run 2026-12-03). The compiled path is `.memcached(handler)`. Missing example: `Listener::builder().accept("memcached")` serving one `get`.

### Several servers, sharding, and a pool

Gap, no snippet. The config struct `MemcachedClientConfig` (`proxima-memcached/src/client/config.rs:31-43`) holds one host and one port, and `MemcachedClientUpstream` keeps one cached connection, "pool of one" (`proxima-memcached/src/client/pipe.rs:56-58`). `grep -rn -i pool proxima-memcached/src` returns only that doc line (`proxima-memcached/src/client/pipe.rs:57`, run 2026-12-03). Missing example: keys spread over several servers, and N concurrent callers sharing one `Client`.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `memcache_jobs/pool/proxima/1` (`tools/vsx-arms/benches/memcache_jobs.rs:101-103`) / `memcache_jobs/pool/memcache/1` (`tools/vsx-arms/benches/memcache_jobs.rs:108-110`) | 1 GET through one client handle against a canned loopback memcached text-protocol server, wall clock per batch | 38.425 µs | 28.947 µs | 1.33 (proxima slower) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 |
| `memcache_jobs/pool/proxima/8` (`tools/vsx-arms/benches/memcache_jobs.rs:101-103`) / `memcache_jobs/pool/memcache/8` (`tools/vsx-arms/benches/memcache_jobs.rs:108-110`) | 8 concurrent GETs through one client handle, same server | 207.10 µs | 406.67 µs | 0.509 (proxima faster) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 |
| `memcache_jobs/pool/proxima/64` (`tools/vsx-arms/benches/memcache_jobs.rs:101-103`) / `memcache_jobs/pool/memcache/64` (`tools/vsx-arms/benches/memcache_jobs.rs:108-110`) | 64 concurrent GETs through one client handle, same server | 1.3160 ms | 483.15 µs | 2.72 (proxima slower) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 |

Proxima is slower at 1 caller (1.33 times) and at 64 callers (2.72 times), and faster at 8 (0.509 times) (run of 2026-12-04, i7-9700K 8 cores, Linux 7.3.5-zen1, commit 75a16b1baea). The incumbent is the real `memcache` crate with an r2d2 pool of N connections, driven by N persistent worker threads because the crate is blocking, and the file marks that design as favoring the incumbent (`tools/vsx-arms/benches/memcache_jobs.rs:3-8`). Proxima's `Client` keeps one cached connection (`tools/vsx-arms/benches/memcache_jobs.rs:3-5`). Parity is asserted before timing: both arms read `hello` for every call (`tools/vsx-arms/benches/memcache_jobs.rs:8-9`). The incumbent interval at 8 is 352.14 to 457.56 µs, inside 15% of the middle value.

## Answer table

| question | proxima | memcache clients |
|---|---|---|
| protocol | text (ASCII) only; the binary protocol is not implemented, so a client hard-coded to binary will not interoperate (`proxima-memcached/src/lib.rs:44-50`, `proxima-protocols/src/memcached/mod.rs:3-5`) | upstream docs, not verified here |
| commands parsed | get, gets, set, add, replace, append, prepend, cas, delete, incr, decr, touch, flush_all, stats, version, quit (`proxima-memcached/src/lib.rs:46-48`; enum `Command` at `proxima-protocols/src/memcached/mod.rs:20`) | upstream docs, not verified here |
| client roles | async `MemcachedClientUpstream` over a `StreamUpstream` (`proxima-memcached/src/client/pipe.rs:59`), blocking `MemcachedClient<S>` (`proxima-memcached/src/client/blocking.rs:13`), sans-IO `ClientSession` (`proxima-memcached/src/client/session.rs:45`) | upstream docs, not verified here |
| multi-server, hashing, sharding | none: `MemcachedClientConfig` holds one `host` and one `port`, default 11211 (`proxima-memcached/src/client/config.rs:31-43`); no key-to-server mapping exists in `proxima-memcached/src/client/` | upstream docs, not verified here |
| pipelining | none: `submit` returns `ReplyPending` while a reply is outstanding (`proxima-memcached/src/client/session.rs:102-105`) | upstream docs, not verified here |
| multiget | codec: `get` carries all keys as one borrowed span (`keys`, `proxima-protocols/src/memcached/mod.rs:22`), walked lazily by `iter_keys` (`proxima-protocols/src/memcached/pipe_contract.rs:247`) | upstream docs, not verified here |
| noreply | reachable through the sans-IO session and blocking driver (they take `MemcachedRequest`); the async `Request<Bytes>` boundary has no verb for it because every call returns a `Response` (`proxima-memcached/src/client/pipe.rs:32-36`) | upstream docs, not verified here |
| auth | none: no handshake phase; SASL "exists in the protocol but is out of scope" (`proxima-memcached/src/client/config.rs:8-11`) | upstream docs, not verified here |
| TLS | the client documents a TLS-wrapped transport as possible (`proxima-memcached/src/lib.rs:13`, `proxima-memcached/src/client/pipe.rs:3`); no TLS code in `proxima-memcached/src` (grep for `tls` matches only those two doc lines, re-run 2026-12-03). Not tested here | upstream docs, not verified here |
| connection pooling | none: "pool of one", one cached connection behind a `Mutex` (`proxima-memcached/src/client/pipe.rs:59-61`) | upstream docs, not verified here |
| UDP mode | codec only: the 8-byte datagram header and an encoder (`proxima-protocols/src/memcached/codec_trait.rs:1-12`); multi-datagram reassembly is out of scope (`:7-11`) | upstream docs, not verified here |
| server side | yes, feature `listen`: `MemcachedFramedApp` plus `MemcachedAnyProtocol`, mounted through `Listener::builder().accept("memcached")` over the generic `FramedAny` driver (`proxima-memcached/src/lib.rs:15-33`); `quit` and protocol violations close, a shed `noreply` command stays silent (`proxima-memcached/src/framed_app.rs:7-12`, `proxima-memcached/src/lib.rs:29-33`) | none, client libraries |
| no_std tier | codec: `memcached = ["link-alloc","dep:thiserror"]` (`proxima-protocols/Cargo.toml:94`), in the alloc floor set (`scripts/_floor-crate-matrix.sh:91`). `proxima-memcached --no-default-features` is codec re-exports only; `client` and `listen` imply `std` (`proxima-memcached/src/lib.rs:36-37,52`, `proxima-memcached/Cargo.toml:38-39,44,72`; gate cell `scripts/_floor-crate-matrix.sh:268`). Not built this session | upstream docs, not verified here |

## Measured

Fresh-run table. Every number comes from one run at commit `930bb0fcb18` on `i7-9700K 8 cores, Linux 7.3.5-zen1`, dated in each row; no number from an earlier run is carried on this page. Time rows, criterion interval midpoint, unit in each cell; lower is better. `B` is `proxima-protocols/benches/bench_memcached.rs` and `F` is `proxima-protocols/benches/bench_memcached_frame_ownership.rs`. Each loop-built row cites the `bench_function` line and the line that names its workload.

No row has an incumbent crate. The comparator is named per row:

- `parity` is a hand-rolled parser for the same scope, written in `B` (`B:51-170`). It is not an incumbent.
- `own_frame_zero_copy` is a bench-local variant of production `own_frame` that slices with `Bytes::slice_ref` (`F:41-48`). It is not an external crate.
- `parse_frame` and `memcached_frame_end_to_end` have no second arm. The end-to-end arm drives the generic `FramedAny` pipe with a zero-allocation stand-in handler, not `MemcachedFramedApp` (`F:59-64`, struct at `F:304`).

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `memcached_get/proxima` (`B:184`) / `memcached_get/parity` (`B:195`; hand-rolled parser) | 9.0513 ns | 10.373 ns | 0.87 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `memcached_set/proxima` (`B:213`) / `memcached_set/parity` (`B:228`; hand-rolled parser) | 26.599 ns | 31.455 ns | 0.85 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `memcached_delete/proxima` (`B:245`) / `memcached_delete/parity` (`B:255`; hand-rolled parser) | 11.699 ns | 16.173 ns | 0.72 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `memcached_own_frame_owned_vec/get_16b` (`F:372`, label `F:179`) / `memcached_own_frame_zero_copy/get_16b` (`F:397`; bench-local variant, not a crate) | 28.651 ns | 39.456 ns | 0.73 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_own_frame_owned_vec/set_1kb_value` (`F:372`, label `F:184`) / `memcached_own_frame_zero_copy/set_1kb_value` (`F:397`; bench-local variant, not a crate) | 38.977 ns | 36.187 ns | 1.08 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_own_frame_owned_vec/set_8kb_value` (`F:372`, label `F:189`) / `memcached_own_frame_zero_copy/set_8kb_value` (`F:397`; bench-local variant, not a crate) | 39.247 ns | 36.190 ns | 1.08 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_own_frame_owned_vec/set_64kb_value` (`F:372`, label `F:194`) / `memcached_own_frame_zero_copy/set_64kb_value` (`F:397`; bench-local variant, not a crate) | 38.819 ns | 36.685 ns | 1.06 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_own_frame_owned_vec/multiget_20keys` (`F:372`, label `F:199`) / `memcached_own_frame_zero_copy/multiget_20keys` (`F:397`; bench-local variant, not a crate) | 28.774 ns | 360.39 ns | 0.08 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_own_frame_owned_vec/malformed_unknown_verb` (`F:372`, label `F:204`) / `memcached_own_frame_zero_copy/malformed_unknown_verb` (`F:397`; bench-local variant, not a crate) | 17.114 ns | 17.576 ns | 0.97 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_own_frame_owned_vec/malformed_oversized` (`F:372`, label `F:209`) / `memcached_own_frame_zero_copy/malformed_oversized` (`F:397`; bench-local variant, not a crate) | 17.471 ns | 17.328 ns | 1.01 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_parse_frame/get_16b` (`F:352`, label `F:179`) / no incumbent arm | 16.433 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_parse_frame/set_1kb_value` (`F:352`, label `F:184`) / no incumbent arm | 34.366 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_parse_frame/set_8kb_value` (`F:352`, label `F:189`) / no incumbent arm | 34.753 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_parse_frame/set_64kb_value` (`F:352`, label `F:194`) / no incumbent arm | 35.811 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_parse_frame/multiget_20keys` (`F:352`, label `F:199`) / no incumbent arm | 64.499 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_parse_frame/malformed_unknown_verb` (`F:352`, label `F:204`) / no incumbent arm | 10.886 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_parse_frame/malformed_oversized` (`F:352`, label `F:209`) / no incumbent arm | 33.329 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_frame_end_to_end/get_16b` (`F:422`, label `F:179`) / no incumbent arm | 112.63 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_frame_end_to_end/set_1kb_value` (`F:422`, label `F:184`) / no incumbent arm | 114.35 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_frame_end_to_end/set_8kb_value` (`F:422`, label `F:189`) / no incumbent arm | 114.18 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_frame_end_to_end/set_64kb_value` (`F:422`, label `F:194`) / no incumbent arm | 114.52 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_frame_end_to_end/multiget_20keys` (`F:422`, label `F:199`) / no incumbent arm | 657.53 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_frame_end_to_end/malformed_unknown_verb` (`F:422`, label `F:204`) / no incumbent arm | 58.195 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `memcached_frame_end_to_end/malformed_oversized` (`F:422`, label `F:209`) / no incumbent arm | 79.936 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |

24 rows. The `F` bench also prints an allocation table from the same invocation (`print_alloc_report`, `F:439`; run once by `alloc_report_bench`, `F:506`); allocation counts are asserted by the test `memcached_frame_ownership_alloc` (`proxima-protocols/Cargo.toml:437-440`).

```
cargo bench -p proxima-protocols --bench bench_memcached --features memcached
cargo bench -p proxima-protocols --bench bench_memcached_frame_ownership --features memcached-codec-trait
```

The first fills the three `B` rows: `required-features = ["memcached"]` at `proxima-protocols/Cargo.toml:430`. The second fills the 21 `F` rows: `required-features = ["memcached-codec-trait"]` at `proxima-protocols/Cargo.toml:435`.

## Run it

Run from the repo root.

| target | command |
|---|---|
| codec vs hand-rolled parity | `cargo bench -p proxima-protocols --bench bench_memcached --features memcached` (`proxima-protocols/Cargo.toml:427-430`) |
| frame ownership | `cargo bench -p proxima-protocols --bench bench_memcached_frame_ownership --features memcached-codec-trait` (`proxima-protocols/Cargo.toml:432-435`) |
| frame-ownership allocation assertions | `cargo test -p proxima-protocols --features memcached-codec-trait --test memcached_frame_ownership_alloc` (`proxima-protocols/Cargo.toml:437-440`) |
| client and server end to end | `cargo test -p proxima-memcached --features listen --test any_protocol_end_to_end` (`proxima-memcached/Cargo.toml:109-112`) |

## Gaps

| missing bench or arm | what closes it |
|---|---|
| a client crate arm for set and multiget latency against a local memcached | the only client-crate arm is the pooled GET job against a canned server (`tools/vsx-arms/benches/memcache_jobs.rs:108-110`); no arm times set or multiget, and none runs against a real `memcached` process |
| server-side arm: `MemcachedFramedApp` through the listener against a real `memcached` under one client load | a harness driving both servers with one client; none exists. `memcached_frame_end_to_end` uses a stand-in handler, not `MemcachedFramedApp` |
| noreply, pipelined and UDP-mode paths | no bench exists for any of them |

## Where the designs differ

| mechanism | proxima | memcache clients |
|---|---|---|
| owned request | `MemcachedRequest<T = Bytes>` fields are `Bytes` windows sliced from the parse buffer (`proxima-protocols/src/memcached/pipe_contract.rs:91-131`, `proxima-protocols/src/memcached/frame_codec.rs:229-233`), and multiget keys are one untouched span (`:93-95`) | upstream docs, not verified here |
| client state | `ClientSession` is a sans-IO FSM, "idle" or "reply pending", no handshake phase (`proxima-memcached/src/client/session.rs:1-12`) | upstream docs, not verified here |
| server driver | no bespoke accept loop: the generic stateless `FramedAny` driver shared by every request/reply wire (`proxima-memcached/src/lib.rs:21-33`) | none |
| shared codec | the same `parse_command`/`parse_reply` serve the client and server halves (`proxima-memcached/src/lib.rs:66-69`) | client library only |
