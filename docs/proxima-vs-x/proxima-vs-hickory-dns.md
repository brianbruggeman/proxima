# proxima vs hickory-dns

Counterpart: `proxima-dns`, a stub resolver client pipe (`DnsClientUpstream`) and UDP and TCP servers (`DnsUdpAnyProtocol`, `DnsAnyProtocol`, `DnsDatagramProtocol`) over the sans-IO RFC 1035 codec in `proxima_protocols::dns` (`proxima-dns/src/lib.rs:1-29`). Incumbent: the hickory-dns family. The only member present locally is `hickory-proto` 0.26.1, a protocol crate (`./Cargo.lock:2219-2220`; registry copy `<cargo registry src>/index.crates.io-1949cf8c6b5b557f/hickory-proto-0.26.1`). No `hickory-resolver`, `hickory-client`, `hickory-server`, `hickory-net` or `trust-dns` crate is in the registry, `Cargo.lock` or any `Cargo.toml` (`grep -rniE 'rdkafka|lapin|rumqtt|hickory-(resolver|client|server|net)|trust-dns' --include=Cargo.toml --include=Cargo.lock .`, excluding `.wt/`, `target/`, `.claude/`, matches nothing, run 2026-12-03). `hickory-proto` is a dev-dependency of `proxima-protocols` (`proxima-protocols/Cargo.toml:367`, pin `./Cargo.toml:178`). Every fact about the hickory resolver, client and server is "upstream docs, not verified here".

Status: partial. A codec-level comparison exists against `hickory-proto`; its own header calls it "NOT a like-for-like comparison" and a "sizing reference" (`bench_dns.rs:25-29`). No resolver-vs-resolver or server arm exists.

## Use it

Three jobs people use the hickory family for: answer DNS queries on a port, resolve a name, and decode a DNS message. Each job shows proxima's universal front door first (the `Listener` or the `Client`), then the protocol crate's own API where one exists, then a Run line and what proxima adds or lacks. Only the third job has an incumbent snippet, because only `hickory-proto` is in the lock.

How to read the blocks. Proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation and `///` or `//!` doc-comment markers are stripped and `// ...` marks lines left out, nothing else is changed. No cargo ran for this page, so none of the commands below was run here; each is the command the file documents, or the `required-features` of its manifest entry.

The hickory resolver, client and server are not on this page as code. `hickory-proto` 0.26.1 is the only hickory crate in `./Cargo.lock` (`grep -n -E '^name = "hickory' Cargo.lock` returns only `hickory-proto`) and in the cargo registry copy (`ls` of the registry source directory lists only `hickory-proto-0.26.1`, run 2026-12-03). `hickory-proto` is the wire codec, so it can stand in for the third job and for none of the first two. For those two the incumbent side is "upstream docs, not verified here", and a snippet written from memory is a claim nothing here can check.

### The two front doors

proxima has one client and one listener for every protocol. `Client::builder` (`src/client/handle.rs:188`) starts a client, and a method from `ClientProtocolExt` (`src/client/protocol.rs:25`) names the protocol and the dial target as a DSN, a connection string such as `dns://9.9.9.9:53`. `.dns(dsn)` is the one used here. `build()` is lazy, so no socket opens until the first `send()` (`src/client/protocol.rs:22-23`). `Client::call` (`src/client/handle.rs:209`) takes a verb and a path and returns a request builder; `send()` runs it.

The listener side is `Listener::builder()`. `.dns(handler)` is the typed sugar (`dns`, `src/listener/protocol.rs:720`). It registers a DNS-over-TCP and a DNS-over-UDP candidate under one open listener, so one bind answers both transports (`proxima-dns/src/lib.rs:21-25`). The builder still wants an HTTP `.handle(pipe)`, as the example below shows.

`App` (`src/app.rs:31`) is the HTTP application type that [proxima-vs-axum.md](proxima-vs-axum.md) compares to axum's `Router`. It has no DNS method: `grep -n -i -E 'dns' src/app.rs` returns no line (run 2026-12-03). A DNS server is mounted on a `Listener`, not on an `App`.

### Serve DNS

The hickory server crate is not in the lock (above), so there is no incumbent side. proxima's handler is a `SendPipe`, proxima's one async step type: a request type `In` goes in and `Result<Out, Err>` comes out. For DNS `In` is `DnsPipeRequest` and `Out` is `DnsPipeReply`. This handler answers every query with one A record, `203.0.113.42`:

```rust
struct StaticA;

impl SendPipe for StaticA {
    type In = DnsPipeRequest;
    type Out = DnsPipeReply;
    type Err = ProximaError;

    async fn call(&self, request: DnsPipeRequest) -> Result<DnsPipeReply, ProximaError> {
        let answer = DnsAnswer::ok(vec![DnsAnswerRecord {
            name: request.payload.name.clone(),
            rtype: 1,
            rclass: 1,
            ttl: 60,
            rdata: ipv4_rdata(std::net::Ipv4Addr::new(203, 0, 113, 42)).to_vec(),
        }]);
        Ok(Response::typed(200, answer))
    }
}

fn handle() -> DnsPipeHandle {
    into_dns_handle(StaticA)
}
```

Source: `StaticA` (`examples/protocol_fleet.rs:149-170`), declared inside `dns_section` (`examples/protocol_fleet.rs:143`). Mounting it on the universal listener:

```rust
let bind = free_loopback_addr()?;
let server = Listener::builder()
    .bind(bind)
    .handle(into_handle(NullHttp))
    .dns(handle())
    .serve()
    .await?;
```

Source: `Listener` (`examples/protocol_fleet.rs:176-182`); `NullHttp` and `free_loopback_addr` are helpers in the same file (`examples/protocol_fleet.rs:28-48`). Run: `cargo run -p proxima-lib --example protocol_fleet --features http1-native,memcached-listener,memcached-client,dns-listener,dns-client,kafka-listener,kafka-client,mqtt-listener,mqtt-client,amqp-listener,amqp-client,sync-wrappers`. That is the `required-features` list of the manifest entry (`./Cargo.toml:1963-1971`). The file's own header run line (`examples/protocol_fleet.rs:16-17`) leaves out `sync-wrappers` (`./Cargo.toml:1970`), and no other feature in that list implies it. The example runs five protocols in turn and exits on the first failure.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `dns_jobs/serve/proxima` (`tools/vsx-arms/benches/dns_jobs.rs:154-157`, closure `ask` `:99`) / `dns_jobs/serve/hickory_server` (`tools/vsx-arms/benches/dns_jobs.rs:158-161`; `hickory-server` `ServerFuture` with a hand-written `RequestHandler`) | one `example.test A` query datagram from a raw tokio `UdpSocket` in, the same 203.0.113.42 reply out, on loopback; both servers are driven by the same client code | 22.006 µs (range 20.565-23.687 µs) | 14.360 µs (range 14.263-14.468 µs) | 1.53 (lower is better; proxima is slower) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |

Proxima is slower here, by about half, and the two ranges do not overlap. The proxima side is the `.dns(handler)` listener of `examples/protocol_fleet.rs:176-182`; the bench header marks the job design-favors incumbent because the hickory arm is the crate's own server loop (`tools/vsx-arms/benches/dns_jobs.rs:6-9`). Both arms assert the same reply before timing (`tools/vsx-arms/benches/dns_jobs.rs:148-151`).

What proxima adds or lacks for this job:

- Adds: a DNS server at all in the same builder as every other protocol, with both transports on one port from one `.dns(handler)` call.
- Lacks: recursion. The example states its scope: "UDP + TCP framing, no DNS-over-QUIC (DoQ), no recursive resolution" and the facade "answers authoritatively from whatever the handler returns" (`examples/protocol_fleet.rs:140-142`).
- Lacks: any compiled `DnsDatagramProtocol` (the dedicated UDP-only listener, `proxima-dns/src/lib.rs:26-29`) example. `grep -rn 'DnsDatagramProtocol' examples tests` returns no line (run 2026-12-03). Missing example: a UDP-only bind through `DnsDatagramProtocol`.

### Resolve a name

Through the `Client`, a query is a verb, a path and a query parameter: the path (leading `/` dropped) is the name, the `type` key picks the record type and defaults to `A` (`DnsClientPipe`, `src/upstreams/dns.rs:13-18`). The reply is JSON. Against the listener above:

```rust
let client = Client::builder().dns(format!("dns://{bind}")).build()?;
let response = client
    .call("QUERY", "/example.test")
    .query("type", "A")
    .send()
    .await?;
let json: serde_json::Value = response.json().await?;
assert_eq!(json["rcode"], 0);
assert_eq!(
    json["records"][0]["rdata"],
    serde_json::json!([203, 0, 113, 42])
);
```

Source: `Client` (`examples/protocol_fleet.rs:184-195`). Run: the same `protocol_fleet` command as above; this is the second half of `dns_section`. The client dials UDP (`examples/protocol_fleet.rs:172-175`).


Source: `Client` (`examples/protocol_fleet.rs:184-195`). Run: the same `protocol_fleet` command as above; this is the second half of `dns_section`. The client dials UDP (`examples/protocol_fleet.rs:172-175`). Building the client alone is a doctest that opens no socket:

```rust
use proxima::{Client, ClientProtocolExt};

let client = Client::builder().dns("dns://1.1.1.1:53").build()?;
```

Source: `dns` (`src/client/protocol.rs:106-108`). Run: `cargo test -p proxima-lib --doc --features dns-client`, which runs every doctest that feature set enables (the method is gated on `dns-client`, `src/client/protocol.rs:111-114`).

Which resolver to ask is data, not code. `DnsResolverConfig` is one type that is the bon builder, the serde shape and the `DNS_RESOLVER_*` environment surface (`proxima-dns/src/client/config.rs:36-42`, `:66`), and the doctest builds it both ways and asserts the two are equal:

```rust
let via_builder = DnsResolverConfig::builder()
    .resolver_ip("9.9.9.9")
    .max_attempts(3)
    .build();
```

Source: `DnsResolverConfig` (`proxima-dns/src/client/config.rs:49-52`). The defaults are resolver `1.1.1.1`, port 53, 2000 ms query timeout and 2 send attempts (`proxima-dns/src/client/config.rs:75,81,88,96`). Run: `cargo test -p proxima-dns --features client --doc` (the `client` feature, `proxima-dns/Cargo.toml:54`).

The protocol crate's own API takes a datagram factory and that config directly, with no registry and no DSN. `new` never touches the network; a UDP socket opens on the first query:

```rust
use std::sync::Arc;
use proxima_dns::{DnsClientUpstream, DnsResolverConfig};
use proxima_net::prime::PrimeDatagramFactory;

let resolver = DnsClientUpstream::new(Arc::new(PrimeDatagramFactory), DnsResolverConfig::default());
```

Source: `DnsClientUpstream` (`proxima-dns/src/client/pipe.rs:65-69`), a doctest. Run: the same `cargo test -p proxima-dns --features client --doc`.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `dns_job_resolve-a-name/proxima` (`proxima-protocols/benches/bench_dns.rs:482-488`) / `dns_job_resolve-a-name/hickory_proto` (`proxima-protocols/benches/bench_dns.rs:489-495`; `hickory-proto` `Message`) | encode one A query for `example.test` and decode a canned two-address reply to an address list; no socket, no resolver; the query bytes and the addresses are asserted equal before timing (`proxima-protocols/benches/bench_dns.rs:477-479`) | 60.315 ns | 565.85 ns | 0.107 (lower is better) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |

Both ranges are inside ±15% (proxima 60.019-60.642 ns, incumbent 563.32-568.72 ns; run of 2026-12-04, i7-9700K 8 cores, Linux 7.3.5-zen1, commit 75a16b1baea). This row times the codec on each side, not proxima's `Client` `.dns(..)` path nor `hickory-resolver`: hickory builds an owned `Message` and proxima walks borrowed records.

What proxima adds or lacks for this job:

- Adds: the same two lines resolve over any protocol's client; only the DSN method changes. The reply is JSON with an `rcode` and a `records` array (`examples/protocol_fleet.rs:191-198`).
- Adds: a retry count in the config, because UDP has no delivery guarantee (`proxima-dns/src/client/config.rs:93-95`).
- Lacks: a resolver as hickory-resolver is usually understood. The crate's own absence check, re-run 2026-12-03, `grep -rniE '\bcach|resolv\.conf|root hint|iterative|dnssec|rrsig|dnskey|edns' proxima-dns/src proxima-protocols/src/dns`, hits only a doc comment about a receive buffer (`proxima-dns/src/client/pipe.rs:32-33`, per this page's answer table). So there is no cache, no system resolver file read, no iterative resolution and no DNSSEC.
- Lacks: a typed answer. The `Client` path returns JSON and the caller indexes it, as the block above shows.

### Decode a DNS message

This job has an incumbent snippet, because `hickory-proto` is in the lock (`./Cargo.lock:2219-2220`). hickory-proto decodes a whole message into an owned, typed `Message`:

```rust
pub fn from_vec(buffer: &[u8]) -> Result<Self, DecodeError> {
    let mut decoder = BinDecoder::new(buffer);
    Self::read(&mut decoder)
}
```

Source: `from_vec` (`hickory-proto-0.26.1/src/op/message.rs:493-496`), read from the locked registry copy. proxima's sans-IO codec walks the same bytes with borrowed views, one function per layer. This is the "count the A records" arm of the codec bench, which gives both libraries the same input and the same output type (`proxima-protocols/benches/bench_dns.rs:340-347`):

```rust
fn workload_count_a_records_proxima(msg: &[u8]) -> usize {
    use proxima_protocols::dns::{RData, parse_header, parse_question, parse_record};
    let header = parse_header(msg).expect("header");
    let (_question, q_used) = parse_question(msg, 12).expect("question");
    let mut cursor = 12 + q_used;
    let mut count = 0usize;
    for _ in 0..header.ancount {
        let (record, used) = parse_record(msg, cursor).expect("record");
        if matches!(record.rdata, RData::A(_)) {
            count += 1;
        }
        cursor += used;
    }
    count
}
```

Source: `workload_count_a_records_proxima` (`proxima-protocols/benches/bench_dns.rs:348-362`). The hickory arm of the same bench is the compiled call site of the incumbent (`proxima-protocols/benches/bench_dns.rs:364-372`). Run: `cargo bench -p proxima-protocols --bench bench_dns --features dns` (`proxima-protocols/Cargo.toml:393-396`). The numbers are in the table under this job. The bench's own header calls the comparison "NOT a like-for-like comparison" and a "sizing reference" (`proxima-protocols/benches/bench_dns.rs:25-29`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `dns_workload_count_a/proxima` (`proxima-protocols/benches/bench_dns.rs:391`) / `dns_workload_count_a/hickory` (`proxima-protocols/benches/bench_dns.rs:397`; crate `hickory-proto` 0.26.1; count A records in one response) | decode one response and count its A records; both arms assert the same count before timing; no socket | 95.282 ns | 567.86 ns | 0.17 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `dns_parse_proxima/response_full` (`proxima-protocols/benches/bench_dns.rs:75`) / `dns_parse_hickory/response_full` (`proxima-protocols/benches/bench_dns.rs:280`; crate `hickory-proto` 0.26.1) | decode one full response message to a parsed form; proxima borrows, hickory owns; no socket | 28.497 ns | 187.26 ns | 0.15 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

Both arms see the same bytes in one process and no socket is opened. The hickory arm is `hickory-proto` `Message::from_vec`, the crate the job's incumbent snippet quotes. Both bench groups are marked incumbent-favouring by the bench header (`proxima-protocols/benches/bench_dns.rs:25-34`), so the 0.17 and 0.15 ratios include a scope difference: hickory builds an owned typed message and proxima returns borrowed views.

What proxima adds or lacks for this job:

- Adds: borrowed records instead of an owned tree. The bench header says "proxima walks borrowed records; hickory parses to owned + filters by RecordType" (`proxima-protocols/benches/bench_dns.rs:31-33`).
- Lacks: the typed `Message` of hickory. The caller loops `parse_record` by hand and matches `RData`, as the block above shows.

## Answer table

Absence claims come from `grep -rniE '\bcach|resolv\.conf|root hint|iterative|dnssec|rrsig|dnskey|edns' proxima-dns/src proxima-protocols/src/dns`, re-run 2026-12-03. Its only hit is a doc comment about a receive buffer (`proxima-dns/src/client/pipe.rs:32-33`).

| question | proxima-dns | hickory-dns |
|---|---|---|
| record types | typed `RData`: A, AAAA, CNAME, NS, PTR; every other type is `Raw { rtype, bytes }` (`proxima-protocols/src/dns/mod.rs:129-140`); the encoder builds A and AAAA rdata (`ipv4_rdata`, `ipv6_rdata`, `proxima-dns/src/lib.rs:74`) | `hickory-proto` is "owned typed Record / Message structs supporting every RDATA variant" per the bench header (`bench_dns.rs:16-19`); resolver: upstream docs, not verified here |
| client | `DnsClientUpstream::query(name, qtype, qclass)` over a caller-injected `DatagramFactory`; one configured upstream `resolver_ip`, default 1.1.1.1, port 53 (`proxima-dns/src/client/pipe.rs:136`, `proxima-dns/src/client/config.rs:16-19,78,84`) | upstream docs, not verified here |
| retries and timeout | `max_attempts` default 2, `query_timeout_ms` default 2000 (`proxima-dns/src/client/config.rs:88-99`, `proxima-dns/src/client/pipe.rs:136-143`) | upstream docs, not verified here |
| DoT | no TLS code in the crate; `with_tcp_only()` sends every exchange over a caller-supplied stream upstream, "the transport mode required by DNS-over-TLS" (`proxima-dns/src/client/pipe.rs:101-109`); the caller brings the TLS stream | upstream docs, not verified here |
| DoH | feature `doh`: `with_doh_upstream(PipeHandle)` over a `proxima-http` HTTP/1.1 pipe (`proxima-dns/src/client/pipe.rs:111-119`, `proxima-dns/Cargo.toml:68-73`) | upstream docs, not verified here |
| DoQ | absent (`proxima-dns/src/lib.rs:37`); a `.quic()` pairing is described as a named config error (`proxima-dns/src/lib.rs:38-41`); that method is outside this crate, not opened | upstream docs, not verified here |
| TCP | on a `TC=1` UDP reply the client retries over `with_tcp_upstream` when attached, else returns the truncated answer (`proxima-dns/src/client/pipe.rs:88-99,174-177`) | upstream docs, not verified here |
| DNSSEC | absent (grep above) | `hickory-proto` has `dnssec-ring`, `dnssec-aws-lc-rs` features (`hickory-proto-0.26.1/Cargo.toml:63,74,80`); resolver: upstream docs, not verified here |
| EDNS0 | not sent: the encoder writes `arcount` 0 (`proxima-protocols/src/dns/encode.rs:109`) and no OPT record is built (grep above); the client's 4096-byte receive buffer comment mentions EDNS0 but nothing negotiates it (`proxima-dns/src/client/pipe.rs:31-33`) | upstream docs, not verified here |
| caching | none (grep above) | upstream docs, not verified here |
| recursion | the client sets RD=1 and asks one configured upstream (`proxima-dns/src/client/pipe.rs:241`, `proxima-dns/src/client/session.rs:24-29`); no iterative resolution, no search list, no system resolver config (grep above) | upstream docs, not verified here |
| server | UDP (`DnsUdpAnyProtocol`, `DnsDatagramProtocol`) and TCP (`DnsAnyProtocol`, 2-byte length prefix) answer from a handler pipe you supply; no zone store (`proxima-dns/src/lib.rs:21-29`, `proxima-dns/src/any_protocol.rs:1-6`, `proxima-dns/src/pipes.rs:23-60`) | upstream docs, not verified here |
| server flags | `authoritative` and `recursion_available` are set by the handler's `DnsAnswer`; `DnsAnswer::ok` defaults `recursion_available` to true (`proxima-dns/src/pipes.rs:56-84`) | upstream docs, not verified here |
| `no_std` | wire-layer re-exports only at `--no-default-features`, claimed to link on `thumbv7m-none-eabi` (`proxima-dns/src/lib.rs:43-47`); not run here | upstream docs, not verified here |

## Measured

Fresh-run table. Every number comes from one run at commit `930bb0fcb18` on `i7-9700K 8 cores, Linux 7.3.5-zen1`, dated in each row; no number from an earlier run is carried on this page. Time rows, criterion interval midpoint; lower is better. `B` is `proxima-protocols/benches/bench_dns.rs`.

The incumbent arm is one of two kinds, named per row. `dns_parse_hickory` and `dns_workload_count_a/hickory` are the crate `hickory-proto` 0.26.1, `Message::from_vec` (`B:274-287`). It builds owned typed records, so the file header marks both groups incumbent-favouring and calls the first a sizing reference, not a like-for-like comparison (`B:25-34`). `dns_parse_parity` is a hand-rolled parser (`mod parity`, `B:96`), not an incumbent. The count-A row asserts both arms return the same count before timing (`B:387-390`).

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `dns_parse_proxima/response_full` (`B:75`) / `dns_parse_parity/response_full` (`B:260`; hand-rolled parser) | 28.497 ns | 19.228 ns | 1.48 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `dns_parse_proxima/response_full` (`B:75`) / `dns_parse_hickory/response_full` (`B:280`; crate `hickory-proto` 0.26.1) | 28.497 ns | 187.26 ns | 0.15 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `dns_workload_count_a/proxima` (`B:391`) / `dns_workload_count_a/hickory` (`B:397`; crate `hickory-proto` 0.26.1; count A records in one response) | 95.282 ns | 567.86 ns | 0.17 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

3 rows. No row exercises the DoH path (feature `doh`, `proxima-dns/Cargo.toml:68`).

```
cargo bench -p proxima-protocols --bench bench_dns --features dns
```

`required-features = ["dns"]` is at `proxima-protocols/Cargo.toml:396`; the `[[bench]]` entry is `:393-396`, and `dns = ["link-alloc"]` is at `:65`.

## Run it

Run from the repo root.

| target | command |
|---|---|
| codec arms above | `cargo bench -p proxima-protocols --bench bench_dns --features dns` (`proxima-protocols/Cargo.toml:393-396`) |

Criterion output lands in `target/criterion/`.

## Gaps

| missing bench or arm | what closes it |
|---|---|
| any hickory-resolver arm: lookup against one local authoritative server | a `hickory-resolver` dev-dependency and a bench against `DnsAnyProtocol`; neither exists |
| a DoH arm | no bench exercises `with_doh_upstream`; one needs a local DoH endpoint |
| EDNS0, DNSSEC validation, caching, DoQ, record types beyond A/AAAA/CNAME/NS/PTR | not implemented; port the feature, then add the arm |
| hickory resolver, client and server feature lists | upstream docs; nothing local |

## Where the designs differ

| mechanism | proxima-dns | hickory-dns |
|---|---|---|
| decode | lazy `Name` over the message buffer, no per-name allocation; unknown RDATA kept as raw bytes (`proxima-protocols/src/dns/mod.rs:135-158`) | `hickory-proto` builds owned typed records (`bench_dns.rs:16-19`) |
| client | stub resolver: one upstream, retry count, optional TCP and DoH attachments (`proxima-dns/src/client/pipe.rs:45-58,88-119`) | upstream docs, not verified here |
| ids | one counter per client advances on every send, including retries (`proxima-dns/src/client/pipe.rs:52-57`) | upstream docs, not verified here |
| server | handler pipe per query; UDP and TCP candidates share one `.any()` bind (`proxima-dns/src/lib.rs:21-29`) | upstream docs, not verified here |
| transport | injected `DatagramFactory` or `StreamUpstream`; encryption is the caller's (`proxima-dns/src/client/pipe.rs:1-8,101-119`) | upstream docs, not verified here |
