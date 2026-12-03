# proxima vs wrk and oha

Counterpart: `tools/rekt`, a load and soak tester built on proxima
(`tools/rekt/README.md:5-7`). Its own "what it competes with" section names two
tiers: the fast tier (wrk for http/1.1, h2load for http/2 and 3, trex for raw
l4) and the ergonomic tier (k6, locust, gatling, vegeta, hurl)
(`tools/rekt/README.md:18-26`). The stated bet is to match the fast tier within
a small factor and beat the ergonomic tier on speed (`:28-30`). The README
itself calls "competes with wrk" a hypothesis until a client-side bench proves it
on the same box (`:265-266`).

Which incumbents have an arm in the tree today:

| tool | arm in the tree | where |
|---|---|---|
| wrk | yes, h1 | `tools/rekt/scripts/bench_h1_matrix.sh:53,168-180`; `tools/rekt/scripts/bench_vs_wrk.sh:102-104` |
| hey | yes, h1 | `tools/rekt/scripts/bench_vs_wrk.sh:106-108` |
| oha | none: no script or example in `tools/rekt` or `scripts/` names it (grep, excluding the tournament results file) | the tournament results file has an oha column (`tournament:47`), produced by a harness that is not in this tree (`tools/rekt/benches/RESULTS_tournament_host-b-linux-x86_64.md:336-354`) |
| h2load, h2load-h3 | none: only comments and docs name it | the tournament results file has an h2load column (`tournament:66-67`); harness not in this tree (`tools/rekt/benches/RESULTS_tournament_host-b-linux-x86_64.md:351-353`) |
| wrk2, k6, vegeta, locust, trex | named in the README, no arm anywhere | grep of `tools/rekt/src`, `examples`, `scripts`, `benches/bench_engine.rs`: 0 hits for wrk2, k6, vegeta |

`tournament` is `tools/rekt/benches/RESULTS_tournament_host-b-linux-x86_64.md`.

None of the incumbents is vendored: install `wrk` and `hey` yourself, and the
scripts skip an arm whose binary is not on `PATH`. Record each binary's
version beside its results.

Incumbent facts below are marked "upstream docs, not verified here" because no
source checkout of wrk, oha or h2load is in this tree.

## Answer table

| question | rekt | incumbents |
|---|---|---|
| open vs closed loop | both. A stage with no `rate` is flat out, closed loop; a stage with `rate = "N/s"` is paced open loop (`tools/rekt/src/scenario.rs:172-179`). The raw `rekt_load`, `rekt_h2`, `rekt_h3` drivers are closed loop on purpose (`tools/rekt/README.md:195-196`) | wrk and h2load: closed loop by design, upstream docs, not verified here. The tournament runs them at fixed concurrency for a duration (`tournament:41,62,308-311`). oha: not verified here |
| coordinated omission | the open loop dispatches an arrival when due, not when the last reply came back; when every connection is busy the arrival is shed into its own bucket, not delayed (`tools/rekt/src/engine.rs:512-528`). Arrival pacing is against absolute time (`tools/rekt/src/sched/mod.rs:3-8`); the naive interval pacer is kept as the baseline that decays (`tools/rekt/src/sched/pacer.rs:44-47`). A test drives a 20 ms target at 500/s and expects shed arrivals (`tools/rekt/src/engine.rs:1263-1283`) | closed-loop wrk, h2load, oha at fixed concurrency measure service time only; that is the closed-loop property. The tournament's TTFB column is a single-request `curl` because the closed-loop clients hide it (`tournament:16-17`). wrk2: not present, not compared |
| protocols | h1 (`rekt_load`), h2 over h2c (`tools/rekt/src/h2load.rs:82`), h3 over native QUIC (`tools/rekt/src/h3load.rs:74`); redis, pgwire, grpc, tcp through `proxima::Client` specs (`tools/rekt/README.md:79-85`, features `tools/rekt/Cargo.toml:28-31`) | wrk: h1 (`tools/rekt/README.md:22`). h2load: h2 and h3 (`tools/rekt/README.md:22`); an h3-capable h2load needs a QUIC build (`tournament:99-108`). oha: not verified here |
| scenario format | typed TOML: `LoadPlan::from_toml` (`tools/rekt/src/scenario.rs:360`) over `Scenario` (`:97`), `Stage` (`:177`), `Thresholds` (`:253`); `rek <file.toml>` (`tools/rekt/src/main.rs:23-27`, `tools/rekt/rek.toml`). Arrival shape `Even` or seeded `Poisson` (`tools/rekt/src/scenario.rs:202-211`) | wrk: Lua scripts, upstream docs, not verified here. h2load and oha: not verified here |
| output | per stage: sent count, p50 p90 p95 p99 p999 (`tools/rekt/src/report.rs:512-519`); thresholds set the exit code (`tools/rekt/src/main.rs:6-19`, `tools/rekt/README.md:255-256`). Raw drivers print completed, errors, requests/sec (`tools/rekt/examples/rekt_load.rs:33-37`) | wrk `--latency` is read for p50 and p99 by the matrix script (`tools/rekt/scripts/bench_h1_matrix.sh:170,173-174`); the tournament table has p50 and p99 columns for oha and h2load (`tournament:43,47,64,67`) |
| histogram | `hdrhistogram`, 3 significant digits, one shard per thread merged on read, latency recorded in microseconds (`tools/rekt/src/report.rs:10-23`) | not verified here for any incumbent |

One gap in rekt itself: the raw closed-loop driver reports only completed,
errors and aggregate rps (`tools/rekt/examples/rekt_load.rs:34-36`), and the
matrix script fills `-` for its p50 and p99 (`bench_h1_matrix.sh:189`). The
tournament file records the same gap and a proposed fix (`tournament:49-55`).
The staged path records latency (`tools/rekt/src/report.rs:179`).

README staleness: `tools/rekt/README.md:192-196,256-258` says the staged CLI
fires a planned count sequentially and that wiring the scheduler in is "the next
runtime step". `tools/rekt/src/engine.rs:439` and `:491` call `open_loop` for
every stage. The README text does not match the code.

## Measured

Every number here comes from a fresh run. Every cell below is `rerun pending`
until a fresh run at a known commit fills it. Nothing recorded earlier is
repeated here. Ratio is rekt over incumbent, so an rps ratio below 1 is a loss
for rekt.

One row per arm in the tree today. Both scripts open their results file with
the provenance block, which fills the date, machine and commit cells
(`bench_vs_wrk.sh:32,113`, `bench_h1_matrix.sh:35,247`). Each arm runs
`TRIALS` times and reports the median rps with its CoV
(`bench_vs_wrk.sh:13-14,83-94`; `bench_h1_matrix.sh:10-11,213-228`); `TRIALS`
fills the runs cell. It is an environment variable for `bench_vs_wrk.sh`
(`:13,24`) and the second positional argument of `bench_h1_matrix.sh`
(`:18,24`).

| arm | rekt | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| rps, rekt vs wrk on `bench_target` (`bench_vs_wrk.sh:42,100,103`) | rerun pending | rerun pending | rerun pending | higher | rerun pending | rerun pending | rerun pending | rerun pending |
| rps, rekt vs hey on `bench_target` (`bench_vs_wrk.sh:42,100,107`) | rerun pending | rerun pending | rerun pending | higher | rerun pending | rerun pending | rerun pending | rerun pending |
| rps, rekt vs wrk driving proxima `bench_server`, server cores 1 2 4 8 (`bench_h1_matrix.sh:168-190,196-241`) | rerun pending | rerun pending | rerun pending | higher | rerun pending | rerun pending | rerun pending | rerun pending |
| rps, rekt vs wrk driving axum `bench_server_axum`, server cores 1 2 4 8 (same lines; the axum pass is the second iteration of the server loop, `:197`) | rerun pending | rerun pending | rerun pending | higher | rerun pending | rerun pending | rerun pending | rerun pending |

Not an arm against these incumbents: `tools/rekt/benches/bench_engine.rs` times
proxima's dispatch layers in process with no network (`:1-2`); its `tokio-compare`
feature (`tools/rekt/Cargo.toml:76-79`) compares prime with tokio inside rekt.

## Run it

Targets exist as `[[example]]` entries needing `--features scheduler`
(`tools/rekt/Cargo.toml:81-107`); `bench_target` and `bench_server_axum` have no
entry and so no required features. The staged CLI, from `tools/rekt/README.md:15`
(`rek` is the `[[bin]]` at `tools/rekt/Cargo.toml:14-16`; it declares no
`required-features`, and the engine call inside is gated by
`#[cfg(feature = "scheduler")]` at `tools/rekt/src/main.rs:29`):

```sh
cd <repo root> && cargo run -p proxima-rekt --features scheduler --bin rek -- tools/rekt/rek.toml
```

rekt against wrk and hey on a fixed target (`tools/rekt/scripts/bench_vs_wrk.sh:11-17`;
builds `bench_target` without features and `rekt_load` with `--features scheduler`,
`:46-47`; runs rekt, then wrk if on PATH, then hey if on PATH, `:100-108`; needs
`jq` and `curl`, `:17`, `:33`; refuses a port that already has a listener,
`:49-53`; writes `RESULTS_vs_wrk_<platform>.md` under `tools/rekt/benches/`, `:35`):

```sh
cd <repo root>/tools/rekt && scripts/bench_vs_wrk.sh 25 5 1 8080
```

Args are `connections_per_thread duration_secs threads port` (`tools/rekt/scripts/bench_vs_wrk.sh:11`); `TRIALS`
sets the run count (`:13`, default 3 at `:24`).

rekt and wrk against proxima and axum across cores (`bench_h1_matrix.sh:18`;
needs wrk, jq, curl and lsof, `:13`, `:53`):

```sh
cd <repo root>/tools/rekt && scripts/bench_h1_matrix.sh 10 3
```

By hand, each from `tools/rekt` with a server already listening:

| target | command | required-features |
|---|---|---|
| `rekt_load` (h1) | `cargo run --release --features scheduler --example rekt_load -- http://127.0.0.1:8080/ <connections_per_core> <duration_secs> <cores>` | `tools/rekt/Cargo.toml:81-83`; usage `examples/rekt_load.rs:1-8` |
| `rekt_h2` | `cargo run --release --features scheduler --example rekt_h2 -- http://127.0.0.1:8090/ 1 64 1 5` | `tools/rekt/Cargo.toml:97-99`; usage `examples/rekt_h2.rs:5-6`; args are connections per core, streams per connection, cores, seconds |
| `rekt_h3` | `cargo run --release --features scheduler --example rekt_h3 -- 127.0.0.1:8094 8 100 1 5` | `tools/rekt/Cargo.toml:105-107`; usage `examples/rekt_h3.rs:5-6` |
| servers | `bench_server`, `bench_server_h2`, `bench_server_h3`, same flags | `tools/rekt/Cargo.toml:89-103` |
| `bench_engine` (prime vs tokio inside rekt) | `cargo bench --bench bench_engine --features tokio-compare` | `tools/rekt/Cargo.toml:76-79` |

`rekt_h2`'s second argument is connections per core, not total
(`examples/rekt_h2.rs:5`); count total connections when matching an incumbent's
`-c`.

Commands were not executed for this page.

## Gaps

Arms and benches that do not exist yet.

| missing | closes it |
|---|---|
| oha arm | a script beside `bench_vs_wrk.sh` that runs `oha` on the same `bench_target` URL |
| h2load arm for `rekt_h2` | a script that runs `h2load` against `bench_server_h2` at the same total connections and streams |
| h2load-h3 arm for `rekt_h3` | a script that runs an h3-built `h2load` against `bench_server_h3` (needs the QUIC build, `tournament:99-108`) |
| tournament and campaign harnesses are not in the tree | check `tournament.sh` and `h3_rerun.sh` (named at `tournament:351`) into `tools/rekt/scripts/` |
| latency percentile for rekt's raw closed-loop drivers | per-request `Instant` sample in `drive_replicated` (`tools/rekt/src/engine.rs:606`), as the tournament proposes (`tournament:53-55`) |
| open-loop head-to-head: no wrk2 or rate-limited oha arm | install wrk2, add an arm at a fixed offered rate, record shed counts |
| k6, vegeta, locust arms though the README names them | an arm each with the same target and a fixed rate |

## Where the designs differ

| axis | rekt | wrk, h2load, oha |
|---|---|---|
| engine | scenario compiles to proxima pipes and a state machine; the hot loop fires pipes (`tools/rekt/README.md:40-43`) | native loops, upstream docs, not verified here |
| client entry | one `proxima::Client` for every protocol (`tools/rekt/README.md:77-85`) | one or two protocols per tool (`tools/rekt/README.md:22-24`) |
| load fan | one `drive_replicated` fan over per-core prime runtimes, `FuturesUnordered` per core (`tools/rekt/src/engine.rs:575-606`) | not verified here |
| in-flight bound | owned by rekt: overflow counts as timeout or shed, never throttles arrivals (`tools/rekt/README.md:215-222`, `tools/rekt/src/sched/mod.rs:6-8`) | not verified here |
| record and replay | `RecordUpstream`, `ReplayUpstream` wrap the client (`tools/rekt/README.md:206-213`) | not in the sources read here |
