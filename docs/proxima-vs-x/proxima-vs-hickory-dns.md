# proxima vs hickory-dns

Counterpart: `proxima-dns`, a stub resolver client pipe (`DnsClientUpstream`) and UDP and TCP servers (`DnsUdpAnyProtocol`, `DnsAnyProtocol`, `DnsDatagramProtocol`) over the sans-IO RFC 1035 codec in `proxima_protocols::dns` (`proxima-dns/src/lib.rs:1-29`). Incumbent: the hickory-dns family. The only member present locally is `hickory-proto` 0.26.1, a protocol crate (`./Cargo.lock:2219-2220`; registry copy `<cargo registry src>/index.crates.io-1949cf8c6b5b557f/hickory-proto-0.26.1`). No `hickory-resolver`, `hickory-client`, `hickory-server`, `hickory-net` or `trust-dns` crate is in the registry, `Cargo.lock` or any `Cargo.toml` (`grep -rniE 'rdkafka|lapin|rumqtt|hickory-(resolver|client|server|net)|trust-dns' --include=Cargo.toml --include=Cargo.lock .`, excluding `.wt/`, `target/`, `.claude/`, matches nothing, run 2026-12-03). `hickory-proto` is a dev-dependency of `proxima-protocols` (`proxima-protocols/Cargo.toml:366`, pin `./Cargo.toml:178`). Every fact about the hickory resolver, client and server is "upstream docs, not verified here".

Status: partial. A codec-level comparison exists against `hickory-proto`; its own header calls it "NOT a like-for-like comparison" and a "sizing reference" (`bench_dns.rs:25-29`). No resolver-vs-resolver or server arm exists.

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

Fresh-run table. Every value cell reads `rerun pending` until the separate bench-rerun ticket fills it from a run at a known commit, with date, machine and commit hash; no number from an earlier run is carried on this page. Time rows, criterion interval midpoint; lower is better. `B` is `proxima-protocols/benches/bench_dns.rs`.

The incumbent arm is one of two kinds, named per row. `dns_parse_hickory` and `dns_workload_count_a/hickory` are the crate `hickory-proto` 0.26.1, `Message::from_vec` (`B:274-287`). It builds owned typed records, so the file header marks both groups incumbent-favouring and calls the first a sizing reference, not a like-for-like comparison (`B:25-34`). `dns_parse_parity` is a hand-rolled parser (`mod parity`, `B:96`), not an incumbent. The count-A row asserts both arms return the same count before timing (`B:387-390`).

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `dns_parse_proxima/response_full` (`B:75`) / `dns_parse_parity/response_full` (`B:260`; hand-rolled parser) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `dns_parse_proxima/response_full` (`B:75`) / `dns_parse_hickory/response_full` (`B:280`; crate `hickory-proto` 0.26.1) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `dns_workload_count_a/proxima` (`B:391`) / `dns_workload_count_a/hickory` (`B:397`; crate `hickory-proto` 0.26.1; count A records in one response) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |

3 rows. No row exercises the DoH path (feature `doh`, `proxima-dns/Cargo.toml:68`).

```
cargo bench -p proxima-protocols --bench bench_dns --features dns
```

`required-features = ["dns"]` is at `proxima-protocols/Cargo.toml:394`; the `[[bench]]` entry is `:391-394`, and `dns = ["link-alloc"]` is at `:65`.

## Run it

Run from the repo root.

| target | command |
|---|---|
| codec arms above | `cargo bench -p proxima-protocols --bench bench_dns --features dns` (`proxima-protocols/Cargo.toml:391-394`) |

Criterion output lands in `target/criterion/`.

## Gaps

| missing bench or arm | what closes it |
|---|---|
| any hickory-resolver arm: lookup against one local authoritative server | a `hickory-resolver` dev-dependency and a bench against `DnsAnyProtocol`; neither exists |
| any server arm against `hickory-server` | same, with a handler returning a fixed A record |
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
