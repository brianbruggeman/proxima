# proxima vs tokio-postgres

Counterpart: `proxima-pgwire`, the PostgreSQL wire facade over the sans-IO codec and session FSM in `proxima-protocols::pgwire_codec`. It is mostly a server: the SQL engine is a user-supplied `QueryRequest -> PgReply` pipe, not a database. It also has a small client (`PgClient`, `PgwireClientUpstream`). Incumbent: tokio-postgres 0.7.18 (`./Cargo.lock:6851-6852`; workspace dependency `./Cargo.toml:239`; registry copy `<cargo registry src>/index.crates.io-1949cf8c6b5b557f/tokio-postgres-0.7.18`, cited as `tokio-postgres-0.7.18/`). tokio-postgres is "an asynchronous, pipelined, PostgreSQL client" (`tokio-postgres-0.7.18/src/lib.rs:1`) and nothing else, so the roles overlap only on the client half.

Status: not measured. There is no client-vs-client bench. The codec bench's incumbent arm is the `pgwire` server-side codec crate 0.28.0 (`./Cargo.lock:3641-3642`, dev-dependency `proxima-protocols/Cargo.toml:380`), not tokio-postgres. `bench_scram_kdf` measures proxima alone.

tokio-postgres is a dev-dependency of `proxima-pgwire` (`proxima-pgwire/Cargo.toml:111`). It is the real-client oracle for proxima's server, never a subject of measurement:

| use | where |
|---|---|
| SCRAM auth accepted with the right password, refused with the wrong one | `proxima-pgwire/tests/integration/client_smoke.rs:515,534` |
| extended query with a binary parameter | `client_smoke.rs:902` |
| simple and extended query draining a streamed row source | `client_smoke.rs:925,950` |
| COPY OUT and COPY IN against the engine | `client_smoke.rs:975,1010` |
| LISTEN/NOTIFY across two connections | `client_smoke.rs:1050` |
| server mounted on the prime runtime, client on an independent tokio runtime | `proxima-pgwire/tests/integration/prime_e2e.rs:15,173-176` |

The differential test against a real PostgreSQL deliberately does not use it: it drives real PG with proxima's own `PgClient` (`proxima-pgwire/tests/differential_realpg.rs:1-6`). The integration target is `[[test]] integration` with `required-features = ["listen"]` (`proxima-pgwire/Cargo.toml:118-121`).

## Answer table

| question | proxima | tokio-postgres 0.7.18 |
|---|---|---|
| roles | server (listener, auth, statement store, LISTEN/NOTIFY, COPY, cancel) and a small client (`proxima-pgwire/src/lib.rs:13-36`) | client only (`tokio-postgres-0.7.18/src/lib.rs:1`) |
| engine | none built in: the SQL engine is any `SendPipe<In = QueryRequest, Out = PgReply>`, so proxima middleware composes onto SQL (`proxima-pgwire/src/lib.rs:3-11`) | n/a |
| extended query, server | Parse/Bind/Describe/Execute/Sync with a per-connection statement and portal store (`proxima-pgwire/src/store.rs:1-10`) capped by `max_statements` and `max_portals`, whose defaults sit at `proxima-pgwire/src/config.rs:109-113` and `:143` | n/a |
| extended query, client | `submit_extended` sends one Parse, Describe, Bind, Execute, Sync round per call with the unnamed statement and text parameters only (`proxima-pgwire/src/client/session.rs:149-188`) | `prepare` returns a `Statement`, `query_raw` binds it (`tokio-postgres-0.7.18/src/client.rs:227`, `:422`) |
| prepared statements, client | none: the statement name is the empty string every call, so nothing is reused (`proxima-pgwire/src/client/session.rs:160`) | upstream `prepare` and `prepare_typed` (`tokio-postgres-0.7.18/src/client.rs:227`, `:235`); caching policy not read |
| pipelining | client: one query in flight, `begin_query` requires `Ready` (`proxima-pgwire/src/client/session.rs:249-257`) | pipelined requests documented (`tokio-postgres-0.7.18/src/lib.rs:43-51`) |
| COPY | server: a `CopyData` request variant and a `CopyOut` reply variant (`proxima-pgwire/src/pipe_contract.rs:187-194`, `:346-349`), exercised by tokio-postgres at `client_smoke.rs:975,1010`. Client: `Verb::CopyData` returns "unsupported client verb" (`proxima-pgwire/src/client/pipe.rs:135-137`) | `copy_in`, `copy_out` (`tokio-postgres-0.7.18/src/client.rs:630`, `:642`) |
| TLS | server: answers `SSLRequest` with `S`, then the caller wraps the stream and re-enters `negotiate` (`proxima-pgwire/src/connection.rs:7-9`, `:308-326`), feature `tls`, default on (`proxima-pgwire/Cargo.toml:64,77`). Client: no `SSLRequest` code in `proxima-pgwire/src/client/`; a TLS-wrapped transport can be injected (`proxima-pgwire/src/client/pipe.rs:3`) | `MakeTlsConnect` trait, caller supplies the connector (`tokio-postgres-0.7.18/src/tls.rs:39`) |
| auth, server | `PgAuth::{Trust, Cleartext, Md5, Scram}` (`proxima-pgwire/src/auth.rs:75-84`); Scram is SCRAM-SHA-256, MD5 is marked deprecated (`:80`); features `scram`, `md5-auth` default on (`proxima-pgwire/Cargo.toml:64,91,94`) | n/a |
| auth, client | trust, cleartext, SCRAM-SHA-256; MD5 and GSS/SSPI are `UnsupportedAuth` (`proxima-pgwire/src/client/session.rs:412-414`) | MD5 (`tokio-postgres-0.7.18/src/connect_raw.rs:183-191`), SCRAM-SHA-256 and SCRAM-SHA-256-PLUS (`tokio-postgres-0.7.18/src/connect_raw.rs:258-264`) |
| connection pooling | none: "pool of one" cached connection (`proxima-pgwire/src/client/pipe.rs:29-31`) | none in the crate: no match for `pool` in `tokio-postgres-0.7.18/README.md` or `tokio-postgres-0.7.18/src/lib.rs` |
| config | `PgClientConfig` (builder, serde, `PGWIRE_CLIENT_*` env, password redacted in `Debug`) (`proxima-pgwire/src/client/config.rs:27-32`, `:66-70`); DSN parsing not checked | `Config`, `connect` (`tokio-postgres-0.7.18/src/config.rs`, not read) |
| runtime | server and client are runtime-agnostic over `futures::io`; default features carry no tokio, `tokio-compat` is opt-in (`proxima-pgwire/Cargo.toml:62-90`) | tokio, `io-util` feature required (`tokio-postgres-0.7.18/Cargo.toml:131-133`) |
| no_std tier | codec `pgwire_codec = ["dep:memchr"]` is tier-3, bare no_std without alloc (`proxima-protocols/Cargo.toml:124-127`, `src/pgwire_codec/mod.rs:13-21`); zero-allocation test `proxima-protocols/tests/pgwire_codec_integration/alloc_counter.rs:262`; gate step builds it for `thumbv7em-none-eabihf` (`scripts/proxima-pgwire-gate.sh:32-37`). The facade needs `std` (`proxima-pgwire/Cargo.toml:12`). Not built this session | not a no_std crate: depends on tokio (`tokio-postgres-0.7.18/Cargo.toml:131`) |

## Measured

Fresh-run table. Every value cell reads `rerun pending` until the separate bench-rerun ticket fills it from a run at a known commit, with date, machine and commit hash; no number from an earlier run is carried on this page. Time rows, criterion interval midpoint in ns; lower is better. `B` is `proxima-protocols/benches/bench_pgwire_codec.rs` and `K` is `proxima-pgwire/benches/bench_scram_kdf.rs`.

The incumbent arm is the crate `pgwire` 0.28.0, labelled `pgwire028` in the bench: decode rows call `pgwire::messages::PgWireFrontendMessage::decode` (`B:289,323`) and encode rows call the crate's `DataRow::encode` and siblings (`B:350`). It is a server-side wire codec, not tokio-postgres, and no hand-rolled parser arm exists in this bench. No row compares a client. The `datarow` rows are loop-built, so each cites the `bench_function` line and the line that names its shape.

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `decode_extended_pipeline/proxima/5msg` (`B:270`) / `decode_extended_pipeline/pgwire028/5msg` (`B:284`; crate `pgwire` 0.28.0) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `decode_query_simple/proxima/query` (`B:310`) / `decode_query_simple/pgwire028/query` (`B:319`; crate `pgwire` 0.28.0) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `encode_datarow/proxima/narrow_4col` (`B:392`, label `B:385`) / `encode_datarow/pgwire028/narrow_4col` (`B:400`; crate `pgwire` 0.28.0) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `encode_datarow/proxima/wide_16col` (`B:392`, label `B:386`) / `encode_datarow/pgwire028/wide_16col` (`B:400`; crate `pgwire` 0.28.0) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `encode_datarow/proxima/large_1col_1kb` (`B:392`, label `B:387`) / `encode_datarow/pgwire028/large_1col_1kb` (`B:400`; crate `pgwire` 0.28.0) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `encode_rowdescription/proxima/6fields` (`B:418`) / `encode_rowdescription/pgwire028/6fields` (`B:430`; crate `pgwire` 0.28.0) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `parse_startup/proxima/startup` (`B:450`) / `parse_startup/pgwire028/startup` (`B:459`; crate `pgwire` 0.28.0) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `encode_auth_ok_ready_sequence/proxima/5msgs` (`B:498`) / `encode_auth_ok_ready_sequence/pgwire028/5msgs` (`B:532`; crate `pgwire` 0.28.0) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `reject_malformed/unknown_tag_0x99` (`B:594`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `reject_malformed/truncated_bind` (`B:601`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `reject_malformed/bind_invalid_format_code` (`B:608`) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `scram_kdf/server_new_pbkdf2_4096` (`K:24`; `ScramServer::new`, PBKDF2-HMAC-SHA256, 4096 iterations, ns per auth) / no incumbent arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |

12 rows.

```
cargo bench -p proxima-protocols --bench bench_pgwire_codec --features pgwire_codec
cargo bench -p proxima-pgwire --bench bench_scram_kdf --features scram
```

The first fills the 11 `B` rows: `required-features = ["pgwire_codec"]` at `proxima-protocols/Cargo.toml:548`. The second fills the `K` row: `required-features = ["scram"]` at `proxima-pgwire/Cargo.toml:126`.

## Run it

Run from the repo root.

| target | command |
|---|---|
| codec vs `pgwire` 0.28 | `cargo bench -p proxima-protocols --bench bench_pgwire_codec --features pgwire_codec` (`proxima-protocols/Cargo.toml:545-548`) |
| SCRAM key derivation cost | `cargo bench -p proxima-pgwire --bench bench_scram_kdf --features scram` (`proxima-pgwire/Cargo.toml:123-126`) |
| tokio-postgres against proxima's server | `cargo test -p proxima-pgwire --test integration --features listen tokio_postgres_` (`proxima-pgwire/Cargo.toml:118-121`; some tests in `client_smoke.rs` drive `psql` (`proxima-pgwire/tests/integration/client_smoke.rs:2-4`), so a libpq install may be needed) |
| real PostgreSQL differential with proxima's client | `PGWIRE_REALPG_HOST=127.0.0.1 cargo test -p proxima-pgwire --test differential_realpg --features scram,listen` (`differential_realpg.rs:13-18`); skips with a logged reason when the host is unset |
| whole facade proof | `bash scripts/proxima-pgwire-gate.sh` (11 steps, `:1-60`) |

## Gaps

| missing bench or arm | what closes it |
|---|---|
| client vs client: connect plus SCRAM, simple query, extended query round trip | a bench in `proxima-pgwire` with `tokio-postgres` already available as a dev-dependency (`proxima-pgwire/Cargo.toml:111`), both clients against one local PostgreSQL; none exists |
| server under a real client: the same query load through tokio-postgres against proxima's server and against PostgreSQL | a harness reusing `client_smoke.rs` setup; none exists |
| tokio-postgres arm for the codec rows | none exists; `bench_pgwire_codec` compares only against the `pgwire` crate |
| SCRAM key derivation against an incumbent | `bench_scram_kdf` has no incumbent arm; none exists |
| prepared-statement reuse, COPY, TLS and pipelining on proxima's client | not implemented (`proxima-pgwire/src/client/session.rs:160`, `proxima-pgwire/src/client/pipe.rs:135-137`); needs a decision before a bench makes sense |
| tokio-postgres statement cache and pool story | read `tokio-postgres-0.7.18/src/prepare.rs` and `tokio-postgres-0.7.18/src/client.rs`; not read here |

## Where the designs differ

| mechanism | proxima | tokio-postgres |
|---|---|---|
| protocol state | sans-IO `Session` FSM in the codec (startup, SSL, GSS, cancel, auth flows, simple and extended query, COPY, ReadyForQuery status) (`proxima-protocols/src/pgwire_codec/mod.rs:28-31`, `proxima-protocols/src/pgwire_codec/session.rs:193`); the client `ClientSession` mirrors it (`proxima-pgwire/src/client/session.rs:1-8`) | upstream docs, not verified here |
| decode output | borrowed views over the caller's buffer, no allocation (`pgwire_codec/mod.rs:13-21`) | upstream docs, not verified here |
| secrets | `subtle::ConstantTimeEq` for every credential comparison, `zeroize` for passwords and SCRAM key material (`proxima-pgwire/Cargo.toml:46-53`) | upstream docs, not verified here |
| the database | not provided: bring an engine as a pipe | n/a, talks to a real server |
| LISTEN/NOTIFY | `NotifyBroker`, delivery only at an idle point after ReadyForQuery (`proxima-pgwire/src/broker.rs:1-12`) | upstream docs, not verified here |
