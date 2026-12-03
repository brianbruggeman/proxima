# proxima vs memcache clients

Counterpart: `proxima-memcached` (text-protocol async client `Pipe` and blocking driver under feature `client`; server side under feature `listen`) over the sans-IO codec in `proxima-protocols::memcached`. Incumbent: the Rust memcached client crates, for example `memcache`, `async-memcached`, `memcache-async`. Those names are from memory. None is in `Cargo.lock` or in the cargo registry copy (`grep -n -E '^name = "(memcache|memcache-async|async-memcached|memcached)"' Cargo.lock` returns nothing; `ls <cargo registry src>/*/ | grep -i memcache` returns nothing, both run 2026-12-03). Every incumbent fact below is "upstream docs, not verified here", and no version is named because none was read.

Status: not measured against any incumbent crate. Neither bench has an incumbent crate arm. One compares the codec to a hand-rolled parser written in the bench file, the other compares production `own_frame` to a bench-local variant of the same function. `bench_memcached.rs:29-31` states the incumbent list is empty on purpose, and `:23-27` says the client crate it first named is not a parser.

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

Fresh-run table. Every value cell reads `rerun pending` until the separate bench-rerun ticket fills it from a run at a known commit, with date, machine and commit hash; no number from an earlier run is carried on this page. Time rows, criterion interval midpoint in ns; lower is better. `B` is `proxima-protocols/benches/bench_memcached.rs` and `F` is `proxima-protocols/benches/bench_memcached_frame_ownership.rs`. Each loop-built row cites the `bench_function` line and the line that names its workload.

No row has an incumbent crate. The comparator is named per row:

- `parity` is a hand-rolled parser for the same scope, written in `B` (`B:51-170`). It is not an incumbent.
- `own_frame_zero_copy` is a bench-local variant of production `own_frame` that slices with `Bytes::slice_ref` (`F:41-48`). It is not an external crate.
- `parse_frame` and `memcached_frame_end_to_end` have no second arm. The end-to-end arm drives the generic `FramedAny` pipe with a zero-allocation stand-in handler, not `MemcachedFramedApp` (`F:59-64`, struct at `F:304`).

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `memcached_get/proxima` (`B:184`) / `memcached_get/parity` (`B:195`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_set/proxima` (`B:213`) / `memcached_set/parity` (`B:228`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_delete/proxima` (`B:245`) / `memcached_delete/parity` (`B:255`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_own_frame_production/get_16b` (`F:372`, label `F:179`) / `memcached_own_frame_zero_copy/get_16b` (`F:397`; bench-local variant, not a crate) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_own_frame_production/set_1kb_value` (`F:372`, label `F:184`) / `memcached_own_frame_zero_copy/set_1kb_value` (`F:397`; bench-local variant, not a crate) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_own_frame_production/set_8kb_value` (`F:372`, label `F:189`) / `memcached_own_frame_zero_copy/set_8kb_value` (`F:397`; bench-local variant, not a crate) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_own_frame_production/set_64kb_value` (`F:372`, label `F:194`) / `memcached_own_frame_zero_copy/set_64kb_value` (`F:397`; bench-local variant, not a crate) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_own_frame_production/multiget_20keys` (`F:372`, label `F:199`) / `memcached_own_frame_zero_copy/multiget_20keys` (`F:397`; bench-local variant, not a crate) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_own_frame_production/malformed_unknown_verb` (`F:372`, label `F:204`) / `memcached_own_frame_zero_copy/malformed_unknown_verb` (`F:397`; bench-local variant, not a crate) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_own_frame_production/malformed_oversized` (`F:372`, label `F:209`) / `memcached_own_frame_zero_copy/malformed_oversized` (`F:397`; bench-local variant, not a crate) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_parse_frame/get_16b` (`F:352`, label `F:179`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_parse_frame/set_1kb_value` (`F:352`, label `F:184`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_parse_frame/set_8kb_value` (`F:352`, label `F:189`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_parse_frame/set_64kb_value` (`F:352`, label `F:194`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_parse_frame/multiget_20keys` (`F:352`, label `F:199`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_parse_frame/malformed_unknown_verb` (`F:352`, label `F:204`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_parse_frame/malformed_oversized` (`F:352`, label `F:209`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_frame_end_to_end/get_16b` (`F:422`, label `F:179`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_frame_end_to_end/set_1kb_value` (`F:422`, label `F:184`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_frame_end_to_end/set_8kb_value` (`F:422`, label `F:189`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_frame_end_to_end/set_64kb_value` (`F:422`, label `F:194`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_frame_end_to_end/multiget_20keys` (`F:422`, label `F:199`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_frame_end_to_end/malformed_unknown_verb` (`F:422`, label `F:204`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `memcached_frame_end_to_end/malformed_oversized` (`F:422`, label `F:209`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |

24 rows. The `F` bench also prints an allocation table from the same invocation (`print_alloc_report`, `F:439`; run once by `alloc_report_bench`, `F:506`); allocation counts are asserted by the test `memcached_frame_ownership_alloc` (`proxima-protocols/Cargo.toml:435-438`).

```
cargo bench -p proxima-protocols --bench bench_memcached --features memcached
cargo bench -p proxima-protocols --bench bench_memcached_frame_ownership --features memcached-codec-trait
```

The first fills the three `B` rows: `required-features = ["memcached"]` at `proxima-protocols/Cargo.toml:428`. The second fills the 21 `F` rows: `required-features = ["memcached-codec-trait"]` at `proxima-protocols/Cargo.toml:433`.

## Run it

Run from the repo root.

| target | command |
|---|---|
| codec vs hand-rolled parity | `cargo bench -p proxima-protocols --bench bench_memcached --features memcached` (`proxima-protocols/Cargo.toml:425-428`) |
| frame ownership | `cargo bench -p proxima-protocols --bench bench_memcached_frame_ownership --features memcached-codec-trait` (`proxima-protocols/Cargo.toml:430-433`) |
| frame-ownership allocation assertions | `cargo test -p proxima-protocols --features memcached-codec-trait --test memcached_frame_ownership_alloc` (`proxima-protocols/Cargo.toml:435-438`) |
| client and server end to end | `cargo test -p proxima-memcached --features listen --test any_protocol_end_to_end` (`proxima-memcached/Cargo.toml:109-112`) |

## Gaps

| missing bench or arm | what closes it |
|---|---|
| any client crate arm: get, set, multiget latency against a local memcached | add one candidate crate as a dev-dependency of a bench in `proxima-memcached`, both clients against one `memcached` process; none exists. Read the crate from the registry first and cite its `Cargo.toml` |
| server-side arm: `MemcachedFramedApp` through the listener against a real `memcached` under one client load | a harness driving both servers with one client; none exists. `memcached_frame_end_to_end` uses a stand-in handler, not `MemcachedFramedApp` |
| noreply, pipelined and UDP-mode paths | no bench exists for any of them |

## Where the designs differ

| mechanism | proxima | memcache clients |
|---|---|---|
| owned request | `MemcachedRequest<T = Bytes>` fields are `Bytes` windows sliced from the parse buffer (`proxima-protocols/src/memcached/pipe_contract.rs:91-131`, `proxima-protocols/src/memcached/frame_codec.rs:229-233`), and multiget keys are one untouched span (`:93-95`) | upstream docs, not verified here |
| client state | `ClientSession` is a sans-IO FSM, "idle" or "reply pending", no handshake phase (`proxima-memcached/src/client/session.rs:1-12`) | upstream docs, not verified here |
| server driver | no bespoke accept loop: the generic stateless `FramedAny` driver shared by every request/reply wire (`proxima-memcached/src/lib.rs:21-33`) | none |
| shared codec | the same `parse_command`/`parse_reply` serve the client and server halves (`proxima-memcached/src/lib.rs:66-69`) | client library only |
