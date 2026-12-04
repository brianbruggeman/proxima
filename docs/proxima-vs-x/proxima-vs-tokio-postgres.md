# proxima vs tokio-postgres

Counterpart: `proxima-pgwire`, the PostgreSQL wire facade over the sans-IO codec and session FSM in `proxima-protocols::pgwire_codec`. It is mostly a server: the SQL engine is a user-supplied `QueryRequest -> PgReply` pipe, not a database. It also has a small client (`PgClient`, `PgwireClientUpstream`). Incumbent: tokio-postgres 0.7.18 (`./Cargo.lock:6851-6852`; workspace dependency `./Cargo.toml:239`; registry copy `<cargo registry src>/index.crates.io-1949cf8c6b5b557f/tokio-postgres-0.7.18`, cited as `tokio-postgres-0.7.18/`). tokio-postgres is "an asynchronous, pipelined, PostgreSQL client" (`tokio-postgres-0.7.18/src/lib.rs:1`) and nothing else, so the roles overlap only on the client half.

Status: not measured. There is no client-vs-client bench. The codec bench's incumbent arm is the `pgwire` server-side codec crate 0.28.0 (`./Cargo.lock:3641-3642`, dev-dependency `proxima-protocols/Cargo.toml:382`), not tokio-postgres. `bench_scram_kdf` measures proxima alone.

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

## Use it

Three jobs people use tokio-postgres for: connect to a server, run a query, and (the side tokio-postgres does not do) be the server. Each job shows proxima's universal front door first (the `Listener` or the `Client`), then the protocol crate's own API, then a Run line and what proxima adds or lacks. The incumbent snippet is tokio-postgres's own crate-level example from the locked registry copy.

How to read the blocks. Proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation and `///` or `//!` doc-comment markers are stripped and `// ...` marks lines left out, nothing else is changed. No cargo ran for this page, so none of the commands below was run here; each is the command the file documents, or the `required-features` of its manifest entry. Running the incumbent snippet needs a PostgreSQL server on localhost; no server was started for this page either.

### The two front doors

proxima has one client and one listener for every protocol. `Client::builder` (`src/client/handle.rs:188`) starts a client, and a method from `ClientProtocolExt` (`src/client/protocol.rs:25`) names the protocol and the dial target as a DSN, a connection string such as `postgres://user:pw@host:port/db`. `.pgwire(dsn)` is the one used here. `build()` is lazy, so no socket opens until the first `send()` (`src/client/protocol.rs:22-23`). `Client::call` (`src/client/handle.rs:209`) takes a verb and a path and returns a request builder; `send()` runs it.

The listener side is `Listener::builder()`. `.pgwire(query)` is the typed sugar (`pgwire`, `src/listener/protocol.rs:567`). The builder still wants an HTTP `.handle(pipe)`, as the example below shows.

`App` (`src/app.rs:31`) is the HTTP application type that [proxima-vs-axum.md](proxima-vs-axum.md) compares to axum's `Router`. It has no pgwire method; the only mentions of pgwire in `src/app.rs` are two comment lines about listener registration (`src/app.rs:330-333`; `grep -n -i 'pgwire' src/app.rs` returns two lines, run 2026-12-03). A PostgreSQL server is mounted on a `Listener`, not on an `App`.

### Connect and query

tokio-postgres connects with `tokio_postgres::connect`, spawns the returned `connection` future on its own task, and queries through the returned `client`. This is the crate's own example, from the locked copy (tokio-postgres 0.7.18, `./Cargo.lock:6851-6852`):

```rust
#[tokio::main] // By default, tokio_postgres uses the tokio crate as its runtime.
async fn main() -> Result<(), Error> {
    // Connect to the database.
    let (client, connection) =
        tokio_postgres::connect("host=localhost user=postgres", NoTls).await?;

    // The connection object performs the actual communication with the database,
    // so spawn it off to run on its own.
    tokio::spawn(async move {
        if let Err(e) = connection.await {
            eprintln!("connection error: {}", e);
        }
    });

    // Now we can execute a simple statement that just returns its parameter.
    let rows = client
        .query("SELECT $1::TEXT", &[&"hello world"])
        .await?;

    // And then check that we got back the same string we sent over.
    let value: &str = rows[0].get(0);
    assert_eq!(value, "hello world");

    Ok(())
}
```

Source: `connect` (`tokio-postgres-0.7.18/src/lib.rs:10-34`). The example is marked `no_run` upstream (`tokio-postgres-0.7.18/src/lib.rs:5`), so the crate compiles it and never runs it.

proxima's version through the `Client`. The verb is `QUERY`, the body is the SQL text, and the reply is JSON with a `kind`, a `columns` array and a `rows` array. This is the test that does it against a real PostgreSQL server:

```rust
let client = crate::Client::builder()
    .pgwire(&dsn)
    .build()
    .expect("build client");
let response = client
    .call("QUERY", "/")
    .body("select 1")
    .send()
    .await
    .expect("send select 1");
let bytes = response.bytes().await.expect("select 1 body");
let reply: Value = serde_json::from_slice(&bytes).expect("decode pgwire reply");
assert_eq!(
    reply["kind"], "query",
    "expected a query reply, got {reply}"
);
assert_eq!(
    reply["columns"].as_array().expect("columns array").len(),
    1,
    "select 1 -> one column"
);
assert_eq!(
    reply["rows"].as_array().expect("rows array").len(),
    1,
    "one row"
);
```

Source: `Client` (`src/upstreams/pgwire.rs:311-336`); `Value` is `serde_json::Value`, imported at `src/upstreams/pgwire.rs:21`. Run: `PGWIRE_REALPG_HOST=127.0.0.1 PGWIRE_REALPG_PORT=5432 PGWIRE_REALPG_PASSWORD=<password> cargo test -p proxima-lib --lib --features pgwire-client,runtime-prime-executor,runtime-prime-inbox-alloc,runtime-prime-reactor,runtime-prime-bgpool pgwire_through_client_queries_real_postgres`. The test needs those four runtime features because `Client` dispatches onto the shared prime runtime (`src/upstreams/pgwire.rs:288-298`). The password defaults to `proxima` and the port to 5432 when unset (`src/upstreams/pgwire.rs:305-307`). Two traps. With `PGWIRE_REALPG_HOST` unset the test prints a skip line and returns, and cargo counts that as a pass (`src/upstreams/pgwire.rs:301-304`). And the DSN user is fixed to `postgres` and the database to `postgres` (`src/upstreams/pgwire.rs:308`).

The protocol crate's own client is blocking and sans-IO: `PgClient` drives the session state machine over any `std::io::Read + Write`, here a plain `TcpStream`, with no runtime. This is the same example's client half, which queries the listener from the next job:

```rust
let stream = TcpStream::connect(addr)?;
let mut client = proxima_pgwire::PgClient::connect(stream, "smoke", "", "smokedb")
    .map_err(|error| ProximaError::Config(format!("pgwire startup + auth: {error}")))?;
let result = client
    .simple_query("select 1")
    .map_err(|error| ProximaError::Config(format!("select 1: {error}")))?;
```

Source: `PgClient` (`examples/pgwire_server.rs:98-103`). The example's own note is that `PgClient` is synchronous `Read + Write`, not a `Future`, so it runs on its own OS thread (`examples/pgwire_server.rs:91-93`).

Microbench: the other pgwire benches are server-side codec rows, with the `pgwire` crate as comparator; this row compares the two clients.

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `pgwire_jobs/connect_and_query/proxima` (`benches/bench_vsx_pgwire.rs:188-190`, closure `proxima_query` `:146`) / `pgwire_jobs/connect_and_query/tokio_postgres` (`benches/bench_vsx_pgwire.rs:191-193`, closure `tokio_postgres_query` `:123`) | a fresh client dials the same canned loopback backend, cleartext auth, one `select 1`, one row read; connection setup is counted, no connection is reused (`benches/bench_vsx_pgwire.rs:9-12`) | 592.07 µs (range 462.50-728.24 µs, wider than ±15%) | 393.71 µs (range 303.22-483.03 µs, wider than ±15%) | 1.50 (lower is better; proxima is slower) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |

Proxima is slower on this row, by about half (run of 2026-12-04, i7-9700K 8 cores, Linux 7.3.5-zen1, commit 75a16b1baea), though both arms have ranges wider than ±15% in this one run and the ranges overlap (462.50-483.03 µs). The arms are driven differently: the proxima arm runs under `futures::executor::block_on` and the incumbent under a two-worker tokio runtime (`benches/bench_vsx_pgwire.rs:173-193`), and the proxima arm also decodes the reply to JSON and checks it (`benches/bench_vsx_pgwire.rs:161-168`). Both read the same one row before timing (`benches/bench_vsx_pgwire.rs:180-185`).

What proxima adds or lacks for this job:

- Adds: the same two lines connect to any protocol. Only the DSN method changes.
- Adds: a blocking client with no runtime at all (`PgClient`), which tokio-postgres is not.
- Lacks: typed rows. tokio-postgres returns `rows[0].get(0)` as a `&str` (`tokio-postgres-0.7.18/src/lib.rs:30`); proxima's `Client` returns JSON that the caller indexes, as the block above shows.
- Lacks: bound parameters through the `Client`. The compiled `Client` example sends SQL text as the body and no `$1` parameter. `grep -rn -E 'call\("(QUERY|PARSE|BIND|EXECUTE)' --include='*.rs' .` returns two lines, `examples/protocol_fleet.rs:186` (a DNS query) and `src/upstreams/pgwire.rs:316` (the block above), run 2026-12-03. Missing example: a parameterized query through `Client::call`.
- Lacks: pipelining as tokio-postgres documents it (`tokio-postgres-0.7.18/src/lib.rs:43-48`). This page does not show a compiled pipelined-query example for proxima.

### Serve PostgreSQL

tokio-postgres is a client only (`tokio-postgres-0.7.18/src/lib.rs:1`), so there is no incumbent side. proxima can be the server, and the SQL engine is a pipe the user supplies: a `QueryRequest` goes in, a `PgReply` comes out. This engine knows one statement, `select 1`:

```rust
struct EchoPipe;

impl SendPipe for EchoPipe {
    type In = QueryRequest;
    type Out = PgReply;
    type Err = ProximaError;

    async fn call(&self, request: QueryRequest) -> Result<PgReply, ProximaError> {
        if !matches!(request.verb, Verb::Query) {
            return Err(ProximaError::Config(format!(
                "example engine received unexpected request {request:?}"
            )));
        }
        let sql = &request.sql;
        let reply = if sql.trim().eq_ignore_ascii_case("select 1") {
            PgReply::Query(QueryReply::rows(
                vec![ColumnDesc::new("?column?", OID_INT4)],
                vec![vec![SqlValue::Int(1)]],
            ))
        } else {
            PgReply::Error(ErrorReply::new(
                "42601",
                format!("example engine only knows select 1, got: {sql}"),
            ))
        };
        Ok(reply)
    }
}
```

Source: `EchoPipe` (`examples/pgwire_server.rs:37-64`). Mounting it on the universal listener:

```rust
let bind = free_loopback_addr()?;

let server = Listener::builder()
    .bind(bind)
    .pgwire(into_pg_handle(EchoPipe))
    .handle(into_handle(NeverDispatch))
    .serve()
    .await?;
```

Source: `Listener` (`examples/pgwire_server.rs:125-132`); `NeverDispatch` is the HTTP handler that errors if reached (`examples/pgwire_server.rs:66-78`), because a pgwire listener carrying its own engine never falls back to it (`examples/pgwire_server.rs:31-36`). Run: `cargo run -p proxima-lib --example pgwire_server --features pgwire` (the header, `examples/pgwire_server.rs:8`, and the manifest entry, `./Cargo.toml:1975-1977`, agree). The example then runs the `PgClient` block above against this listener and exits.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `parse_startup/proxima/startup` (`proxima-protocols/benches/bench_pgwire_codec.rs:450`) / `parse_startup/pgwire028/startup` (`proxima-protocols/benches/bench_pgwire_codec.rs:459`; crate `pgwire` 0.28.0) | parse one startup message from bytes; no socket | 33.579 ns | 298.13 ns | 0.11 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `encode_auth_ok_ready_sequence/proxima/5msgs` (`proxima-protocols/benches/bench_pgwire_codec.rs:498`) / `encode_auth_ok_ready_sequence/pgwire028/5msgs` (`proxima-protocols/benches/bench_pgwire_codec.rs:532`; crate `pgwire` 0.28.0) | encode the 5-message auth-ok and ready sequence to bytes; no socket | 51.145 ns | 45.528 ns | 1.12 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `decode_query_simple/proxima/query` (`proxima-protocols/benches/bench_pgwire_codec.rs:310`) / `decode_query_simple/pgwire028/query` (`proxima-protocols/benches/bench_pgwire_codec.rs:319`; crate `pgwire` 0.28.0) | decode one simple Query message from bytes; no socket | 14.945 ns | 93.269 ns | 0.16 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `decode_extended_pipeline/proxima/5msg` (`proxima-protocols/benches/bench_pgwire_codec.rs:270`) / `decode_extended_pipeline/pgwire028/5msg` (`proxima-protocols/benches/bench_pgwire_codec.rs:284`; crate `pgwire` 0.28.0) | decode a 5-message extended-protocol pipeline from bytes; no socket | 94.565 ns | 281.64 ns | 0.34 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `encode_rowdescription/proxima/6fields` (`proxima-protocols/benches/bench_pgwire_codec.rs:418`) / `encode_rowdescription/pgwire028/6fields` (`proxima-protocols/benches/bench_pgwire_codec.rs:430`; crate `pgwire` 0.28.0) | encode one RowDescription with 6 fields to bytes; no socket | 93.362 ns | 303.52 ns | 0.31 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `encode_datarow/proxima/narrow_4col` (`proxima-protocols/benches/bench_pgwire_codec.rs:392`, label `proxima-protocols/benches/bench_pgwire_codec.rs:385`) / `encode_datarow/pgwire028/narrow_4col` (`proxima-protocols/benches/bench_pgwire_codec.rs:400`; crate `pgwire` 0.28.0) | encode one DataRow of 4 narrow columns to bytes; no socket | 13.599 ns | 170.54 ns | 0.08 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `encode_datarow/proxima/wide_16col` (`proxima-protocols/benches/bench_pgwire_codec.rs:392`, label `proxima-protocols/benches/bench_pgwire_codec.rs:386`) / `encode_datarow/pgwire028/wide_16col` (`proxima-protocols/benches/bench_pgwire_codec.rs:400`; crate `pgwire` 0.28.0) | encode one DataRow of 16 columns to bytes; no socket | 52.971 ns | 288.93 ns | 0.18 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `encode_datarow/proxima/large_1col_1kb` (`proxima-protocols/benches/bench_pgwire_codec.rs:392`, label `proxima-protocols/benches/bench_pgwire_codec.rs:387`) / `encode_datarow/pgwire028/large_1col_1kb` (`proxima-protocols/benches/bench_pgwire_codec.rs:400`; crate `pgwire` 0.28.0) | encode one DataRow of one 1 KB column to bytes; no socket | 12.402 ns | 168.57 ns | 0.07 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

The incumbent arm is the `pgwire` 0.28.0 crate's server-side codec, not tokio-postgres, which is a client and has no server. Rows cover the messages a listener decodes and encodes on a connection: startup, a simple query, an extended pipeline, the auth-ok and ready sequence, a row description and data rows. `reject_malformed/*` and `scram_kdf/server_new_pbkdf2_4096` have no incumbent arm and are in Measured; the listener's handler and the socket are not timed.

What proxima adds or lacks for this job:

- Adds: a PostgreSQL wire server at all, as a `Listener` candidate like every other protocol.
- Lacks: a database. The engine is whatever pipe the caller writes; this example answers `select 1` and nothing else, and returns SQLSTATE `42601` for any other statement (`examples/pgwire_server.rs:57-60`).
- Adds: a second compiled copy of the same wiring as a test, `listener_builder_pgwire_serves_a_real_pgclient` (`tests/e2e/listener_pgwire_native.rs:82-112`). Run: `cargo test -p proxima-lib --test e2e --features pgwire,macros,http-hyper,http3-quinn-compat listener_builder_pgwire_serves_a_real_pgclient`. The `e2e` target requires `macros`, `http-hyper` and `http3-quinn-compat` (`./Cargo.toml:2095-2097`), and the module is mounted by `tests/e2e.rs:34-35`.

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

Fresh-run table. Every number comes from one run at commit `930bb0fcb18` on `i7-9700K 8 cores, Linux 7.3.5-zen1`, dated in each row; no number from an earlier run is carried on this page. Time rows, criterion interval midpoint, unit in each cell; lower is better. `B` is `proxima-protocols/benches/bench_pgwire_codec.rs` and `K` is `proxima-pgwire/benches/bench_scram_kdf.rs`.

The incumbent arm is the crate `pgwire` 0.28.0, labelled `pgwire028` in the bench: decode rows call `pgwire::messages::PgWireFrontendMessage::decode` (`B:289,323`) and encode rows call the crate's `DataRow::encode` and siblings (`B:350`). It is a server-side wire codec, not tokio-postgres, and no hand-rolled parser arm exists in this bench. No row compares a client. The `datarow` rows are loop-built, so each cites the `bench_function` line and the line that names its shape.

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `decode_extended_pipeline/proxima/5msg` (`B:270`) / `decode_extended_pipeline/pgwire028/5msg` (`B:284`; crate `pgwire` 0.28.0) | 94.565 ns | 281.64 ns | 0.34 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `decode_query_simple/proxima/query` (`B:310`) / `decode_query_simple/pgwire028/query` (`B:319`; crate `pgwire` 0.28.0) | 14.945 ns | 93.269 ns | 0.16 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `encode_datarow/proxima/narrow_4col` (`B:392`, label `B:385`) / `encode_datarow/pgwire028/narrow_4col` (`B:400`; crate `pgwire` 0.28.0) | 13.599 ns | 170.54 ns | 0.08 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `encode_datarow/proxima/wide_16col` (`B:392`, label `B:386`) / `encode_datarow/pgwire028/wide_16col` (`B:400`; crate `pgwire` 0.28.0) | 52.971 ns | 288.93 ns | 0.18 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `encode_datarow/proxima/large_1col_1kb` (`B:392`, label `B:387`) / `encode_datarow/pgwire028/large_1col_1kb` (`B:400`; crate `pgwire` 0.28.0) | 12.402 ns | 168.57 ns | 0.07 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `encode_rowdescription/proxima/6fields` (`B:418`) / `encode_rowdescription/pgwire028/6fields` (`B:430`; crate `pgwire` 0.28.0) | 93.362 ns | 303.52 ns | 0.31 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `parse_startup/proxima/startup` (`B:450`) / `parse_startup/pgwire028/startup` (`B:459`; crate `pgwire` 0.28.0) | 33.579 ns | 298.13 ns | 0.11 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `encode_auth_ok_ready_sequence/proxima/5msgs` (`B:498`) / `encode_auth_ok_ready_sequence/pgwire028/5msgs` (`B:532`; crate `pgwire` 0.28.0) | 51.145 ns | 45.528 ns | 1.12 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `reject_malformed/unknown_tag_0x99` (`B:594`) / no incumbent arm | 2.5919 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `reject_malformed/truncated_bind` (`B:601`) / no incumbent arm | 2.6064 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `reject_malformed/bind_invalid_format_code` (`B:608`) / no incumbent arm | 17.379 ns | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `scram_kdf/server_new_pbkdf2_4096` (`K:24`; `ScramServer::new`, PBKDF2-HMAC-SHA256, 4096 iterations, time per auth) / no incumbent arm | 1.8964 ms | no arm | n/a | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

12 rows.

```
cargo bench -p proxima-protocols --bench bench_pgwire_codec --features pgwire_codec
cargo bench -p proxima-pgwire --bench bench_scram_kdf --features scram
```

The first fills the 11 `B` rows: `required-features = ["pgwire_codec"]` at `proxima-protocols/Cargo.toml:550`. The second fills the `K` row: `required-features = ["scram"]` at `proxima-pgwire/Cargo.toml:126`.

## Run it

Run from the repo root.

| target | command |
|---|---|
| codec vs `pgwire` 0.28 | `cargo bench -p proxima-protocols --bench bench_pgwire_codec --features pgwire_codec` (`proxima-protocols/Cargo.toml:547-550`) |
| SCRAM key derivation cost | `cargo bench -p proxima-pgwire --bench bench_scram_kdf --features scram` (`proxima-pgwire/Cargo.toml:123-126`) |
| tokio-postgres against proxima's server | `cargo test -p proxima-pgwire --test integration --features listen tokio_postgres_` (`proxima-pgwire/Cargo.toml:118-121`; some tests in `client_smoke.rs` drive `psql` (`proxima-pgwire/tests/integration/client_smoke.rs:2-4`), so a libpq install may be needed) |
| real PostgreSQL differential with proxima's client | `PGWIRE_REALPG_HOST=127.0.0.1 cargo test -p proxima-pgwire --test differential_realpg --features scram,listen` (`differential_realpg.rs:13-18`); skips with a logged reason when the host is unset |
| whole facade proof | `bash scripts/proxima-pgwire-gate.sh` (11 steps, `:1-60`) |

## Gaps

| missing bench or arm | what closes it |
|---|---|
| client vs client: SCRAM, extended query round trip, a real PostgreSQL | `benches/bench_vsx_pgwire.rs` times cleartext auth and one simple query against a canned loopback backend only; SCRAM, the extended protocol and a real server have no client-vs-client row |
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
