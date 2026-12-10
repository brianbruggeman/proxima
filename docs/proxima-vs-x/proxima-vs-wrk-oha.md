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

## Use it

Three jobs people use wrk or oha for: drive a fixed number of connections at a server for a fixed time and read requests per second, aim the same load at more than one server, and describe a staged run in a file. wrk and oha are not Rust crates and are not in `./Cargo.lock`, so their side of each job is only the command lines the repo's own scripts already run; no script, source or example in the tree runs oha (`grep -rn -w -i 'oha' tools/rekt/scripts tools/rekt/src tools/rekt/examples scripts` returned no line, run 2026-12-03), so no oha command appears here. The only mentions are in the tournament results file, which lists oha as one of its clients (`tools/rekt/benches/RESULTS_tournament_host-b-linux-x86_64.md:11`) and refers to "`-z`'s window" (`:58`), and which is produced by a harness this page says is not in the tree. proxima's side is the load tool `tools/rekt` (package `proxima-rekt`, binary `rek`, `tools/rekt/Cargo.toml:14-16`), which is built on proxima's own pipes.

How to read the blocks. Proxima blocks are copied from the cited lines of files in this repo, shell scripts included; leading indentation and `///` doc-comment markers are stripped and nothing else is changed. No cargo or shell command ran for this page, so none of the commands below was run here; each is the command the file documents, or the `required-features` of its manifest entry.

### The two front doors

proxima has one client and one listener for every protocol, and the load tool is the first place to check how it uses them. The tool's README says the pipe rekt drives is `proxima::Client` (`tools/rekt/README.md:77-85`). The code says otherwise today: the engine's doc comment records that the staged path "used to drive `proxima::Client`" and now drives the raw h1 pipe, `open_h1` over `H1ClientUpstream`; the comment is `tools/rekt/src/engine.rs:127-134` and `open_h1` is at `tools/rekt/src/engine.rs:784`. `grep -n 'Client::from_value' tools/rekt/src` returns no line (run 2026-12-03), and `git log -S'Client::from_value' -- tools/rekt/src` names the commit that removed it, `1c5db40d895`. So the README paragraph and the "client entry" row of this page's design table describe the earlier shape. What a `Listener` is for here: the target. `bench_target` and `bench_server` are proxima servers, and `bench_server_axum` is an axum server, so the same load tool can aim at an axum server and at proxima; [proxima-vs-axum.md](proxima-vs-axum.md) compares the two servers.

### Closed-loop throughput

wrk's shape is threads, total connections and a duration. The script that races it against rekt runs rekt first, then wrk, then hey, each with the same total connection count:

```sh
run_arm "rekt" ": " "${REKT_BIN}" "${URL}" "${CONNECTIONS}" "${DURATION}" "${THREADS}"

if command -v wrk >/dev/null 2>&1; then
  run_arm "wrk -t${THREADS} -c${TOTAL_CONNS}" ":" wrk -t"${THREADS}" -c"${TOTAL_CONNS}" -d"${DURATION}s" "${URL}"
fi

if command -v hey >/dev/null 2>&1; then
  run_arm "hey -c${TOTAL_CONNS}" ":" hey -c "${TOTAL_CONNS}" -z "${DURATION}s" "${URL}"
fi
```

Source: `run_arm` (`tools/rekt/scripts/bench_vs_wrk.sh:100-108`); `TOTAL_CONNS` is `CONNECTIONS * THREADS` (`tools/rekt/scripts/bench_vs_wrk.sh:26`). The wrk line is `wrk -t<threads> -c<total connections> -d<seconds>s <url>`; the hey line is its own flags. The matrix script's wrk arm adds `--latency` to read p50 and p99:

```sh
run_wrk() {
    local url="$1" out="$2"
    wrk -t"${GEN_THREADS}" -c"${TOTAL_CONNS}" -d"${DURATION}s" --latency "${url}" > "${out}" 2>&1
```

Source: `run_wrk` (`tools/rekt/scripts/bench_h1_matrix.sh:168-170`). rekt's side of the same job is a thin driver over the engine. `cores` is the analog of wrk's threads, and the connections are per core, so `-c` equals `cores * connections` (`tools/rekt/examples/rekt_load.rs:3-5`):

```rust
match drive_throughput(&url, connections, cores, Duration::from_secs(seconds)) {
    Ok(throughput) => {
        println!("rekt: {} cores x {} conns = {} connections, {}s", cores, connections, (cores * connections), seconds);
        println!("rekt: {} completed, {} errors", rekt::report::completed(&throughput), rekt::report::failed(&throughput));
        println!("rekt: Requests/sec: {:.2}", rekt::report::per_sec(&throughput));
    }
    Err(error) => {
        eprintln!("rekt_load: {error}");
        std::process::exit(1);
    }
}
```

Source: `drive_throughput` (`tools/rekt/examples/rekt_load.rs:32-42`); the arguments are parsed at `tools/rekt/examples/rekt_load.rs:14-31`, in the order url, connections per core, seconds, cores. The function it calls:

```rust
pub fn drive_throughput(url: &str, connections_per_core: usize, cores: usize, duration: Duration) -> Result<Arc<Metrics>, Error> {
    let url = url.to_string();
    drive_throughput_on(move || open_h1(&url, &PayloadSpec::default()), connections_per_core, cores, duration)
}
```

Source: `drive_throughput` (`tools/rekt/src/engine.rs:702-705`). Its next function, `drive_throughput_on`, takes any pipe opener instead of a URL (`tools/rekt/src/engine.rs:672-686`), which is how a non-HTTP connection could be driven; no compiled non-HTTP caller is on this page, and none was searched for. Run, from `tools/rekt` with a server already listening: `cargo run --release --features scheduler --example rekt_load -- http://127.0.0.1:8080/ <connections_per_core> <duration_secs> <cores>` (`tools/rekt/Cargo.toml:93-95` for the required feature, usage at `tools/rekt/examples/rekt_load.rs:7-8`). To run all three tools against a server the script builds and starts itself: `cd tools/rekt && scripts/bench_vs_wrk.sh 25 5 1 8080`, whose arguments are `connections_per_thread duration_secs threads port` (`tools/rekt/scripts/bench_vs_wrk.sh:11`); it needs `jq` and `curl` (`tools/rekt/scripts/bench_vs_wrk.sh:17`) and skips an arm whose binary is not on `PATH`.

Microbench:

`tools/rekt/scripts/bench_vs_wrk.sh` drives rekt, wrk and hey at the same fixed target, `bench_target` (`:2`), with the same connection count and duration; it measures load-generator efficiency, not the server (`:3-5`). Every tool runs `TRIALS` times (default 3), and the reported rate is the median across trials with its CoV, never the last trial (`:13-14`, `:24`). The loopback target caps near 150k requests per second, so the one-thread row is the per-core comparison (`:7-9`).

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `run_arm "rekt"` (`tools/rekt/scripts/bench_vs_wrk.sh:100`) / `wrk -t1 -c25` (`:103`) | completed requests per second, 1 thread, 25 keep-alive connections, 5 s per trial (defaults `:20-22`) | rerun pending | rerun pending | rerun pending (higher is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| `run_arm "rekt"` (`tools/rekt/scripts/bench_vs_wrk.sh:100`) / `hey -c25` (`:107`) | the same rate against hey with 25 connections | rerun pending | rerun pending | rerun pending (higher is better) | rerun pending | rerun pending | rerun pending | rerun pending |

Run: `tools/rekt/scripts/bench_vs_wrk.sh 25 5 1` (usage `tools/rekt/scripts/bench_vs_wrk.sh:11`); the wrk and hey arms run only when the tool is installed (`:102`, `:106`). The results file starts with the date, machine, load at start and commit (`:15-16`). Every cell reads `rerun pending` until the script runs on the current commit; no number from an earlier run is carried here.

What proxima adds or lacks for this job:

- Adds: one process that is also the load generator's own harness. The script reports the median and coefficient of variation across `TRIALS` runs and never the last trial (`tools/rekt/scripts/bench_vs_wrk.sh:13-14`).
- Adds: a throughput run that is a scenario whose stage names no rate (`tools/rekt/src/scenario.rs:538-539`), so the closed-loop test and the staged run share one config.
- Lacks: an oha arm and an h2load arm. This page's own gaps table lists both.
- Lacks: per-request latency percentiles in `rekt_load`'s own output, which prints completed, errors and requests per second only (`tools/rekt/examples/rekt_load.rs:34-36`); wrk's `--latency` in the matrix script supplies p50 and p99 for the wrk arm.

### Aim the same load at proxima and axum

The matrix script is the compiled place where axum is the other contestant. It builds both servers and loops over them, running wrk and rekt against each at several core counts:

```sh
for server in proxima axum; do
    for cores in ${CORES_LIST}; do
        port=$((PORT_BASE + cell)); cell=$((cell + 1))
        url="http://127.0.0.1:${port}/"

        assert_port_free "${port}"
        "$(server_bin "${server}")" "127.0.0.1:${port}" "${cores}" \
            > "${WORK_DIR}/${server}-${cores}.log" 2>&1 &
        SERVER_PID=$!
```

Source: `server` (`tools/rekt/scripts/bench_h1_matrix.sh:197-205`); the header names the two servers, `examples/bench_server` and `examples/bench_server_axum` (`tools/rekt/scripts/bench_h1_matrix.sh:2-3`), and `server_bin` maps the name to the built binary (`tools/rekt/scripts/bench_h1_matrix.sh:63`). The generator load is fixed across cells, so the server's core count is the only variable (`tools/rekt/scripts/bench_h1_matrix.sh:4-5`). Run: `cd tools/rekt && scripts/bench_h1_matrix.sh 10 3`, as this page's Run it section quotes; the script needs `wrk`, `jq`, `curl` and `lsof` (`tools/rekt/scripts/bench_h1_matrix.sh:12`).

Microbench:

`tools/rekt/scripts/bench_h1_matrix.sh` drives proxima's `bench_server` and axum's `bench_server_axum` with both wrk and rekt across server core counts; the generator load is fixed across cells, so the server's core count is the only variable (`tools/rekt/scripts/bench_h1_matrix.sh:2-5`). Defaults: 4 generator threads x 32 connections, 10 s, 3 trials, cores 1 2 4 8 (`:23-27`). Each cell is the median requests per second over the trials with its CoV, plus wrk's p50 and p99 (`:223-225`).

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `bench_server` / `bench_server_axum`, server cores 1, wrk (`tools/rekt/scripts/bench_h1_matrix.sh:197-215`) | requests per second, median of the trials; wrk p99 in the same cell | rerun pending | rerun pending | rerun pending (higher is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| the same pair, server cores 2, wrk | the same | rerun pending | rerun pending | rerun pending (higher is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| the same pair, server cores 4, wrk | the same | rerun pending | rerun pending | rerun pending (higher is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| the same pair, server cores 8, wrk | the same | rerun pending | rerun pending | rerun pending (higher is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| the same pair, server cores 1, rekt | requests per second, median of the trials; rekt prints no percentiles | rerun pending | rerun pending | rerun pending (higher is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| the same pair, server cores 2, rekt | the same | rerun pending | rerun pending | rerun pending (higher is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| the same pair, server cores 4, rekt | the same | rerun pending | rerun pending | rerun pending (higher is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| the same pair, server cores 8, rekt | the same | rerun pending | rerun pending | rerun pending (higher is better) | rerun pending | rerun pending | rerun pending | rerun pending |

Run: `cd tools/rekt && scripts/bench_h1_matrix.sh 10 3` (usage `tools/rekt/scripts/bench_h1_matrix.sh:18`). On a machine with fewer cores than server cores plus generator threads, the high-core cells oversubscribe the CPU; record the core count in the machine cell. The proxima-vs-axum page carries the same matrix under its throughput section. Every cell reads `rerun pending` until the script runs on the current commit.

What proxima adds or lacks for this job:

- Adds: both servers behind the same URL shape and the same generators, so the comparison is one script.
- Lacks: any number on this page. This page's measured table is `rerun pending`.

### Describe a staged run in a file

wrk has flags; the ergonomic tools this page's opening names (k6 and others) have scripts or files. `rek` takes a path to a TOML file, parses it into a `LoadPlan`, runs the engine and prints a report, and its exit status says whether the thresholds passed:

```rust
let text = std::fs::read_to_string(&path)?;
let plan = LoadPlan::from_toml(&text)?;

#[cfg(feature = "scheduler")]
let metrics = rekt::engine::run(&plan)?;

// without `scheduler` there is no engine to drive; the run is a parse check.
#[cfg(not(feature = "scheduler"))]
let metrics = rekt::report::store();

let (text, passed) = rekt::report::render(&metrics, &plan);
print!("{text}");
Ok(passed)
```

Source: `LoadPlan` (`tools/rekt/src/main.rs:26-38`); the path is the first argument, defaulting to `rek.toml` (`tools/rekt/src/main.rs:23-25`). Without the `scheduler` feature the run is a parse check only (`tools/rekt/src/main.rs:32-34`). The file format that the compiled test parses is two scenarios with a threshold gate:

```toml
cores = 2
connections_per_core = 10

[threshold]
p99 = "250ms"
error_rate = "0.1%"

[[scenario]]
name = "browse"
url = "http://127.0.0.1:8080/"

[scenario.request]
method = "GET"
path = "/"

[[scenario.stage]]
rate = "100/s"
duration = "30s"

[[scenario]]
name = "checkout"
url = "http://127.0.0.1:9090/"

[scenario.request]
method = "POST"
path = "/checkout"
body = "cart=1"

[[scenario.stage]]
duration = "10s"
```

Source: `TWO_SCENARIOS` (`tools/rekt/src/scenario.rs:491-522`), the fixture of the unit test `a_file_carries_more_than_one_scenario` (`tools/rekt/src/scenario.rs:525-534`). Run: `cargo test -p proxima-rekt a_file_carries_more_than_one_scenario`. To run it as a load test, put the TOML in a file and pass the path: `cargo run -p proxima-rekt --features scheduler --bin rek -- <file>` (`tools/rekt/src/main.rs:23-27`, feature gate at `tools/rekt/src/main.rs:29`). That command was not run.

Microbench: time from the plan reaching the tool to the first request arriving at a loopback server. Each tool is spawned as a process against a fresh `127.0.0.1:0` listener per iteration; the clock starts just before the spawn and stops at the first server-side read that returns request bytes, and the tool is killed then, so stage length is not timed. Plan-file and script writes are outside the timing (`tools/rekt/benches/bench_wrk_oha_jobs.rs:1-14`).

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `wrk_oha_jobs/staged_run/rekt` (`tools/rekt/benches/bench_wrk_oha_jobs.rs:266`) / `wrk_oha_jobs/staged_run/wrk` (`:269`) | `rek` handed a TOML plan, paced at 1000/s, against `wrk -t1 -c1 -s <script.lua>`, which has no stages and no pacing flag, so its Lua script carries the method and path (`:3`, `:7-8`, `:14`) | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| `wrk_oha_jobs/staged_run/rekt` (`tools/rekt/benches/bench_wrk_oha_jobs.rs:266`) / `wrk_oha_jobs/staged_run/oha` (`:274`) | the same `rek` run against `oha -c 1 -z <duration> --no-tui -q 1000 <url>`, flags only (`:9-10`, `:18`) | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| `wrk_oha_jobs/staged_run/rekt_in_process` (`tools/rekt/benches/bench_wrk_oha_jobs.rs:267`) / no incumbent | `LoadPlan::from_toml` then `engine::run` on a thread: the `rek` path without exec and dynamic linking, which splits the process arm into tool cost and spawn cost (`:4-6`) | rerun pending | n/a | n/a | rerun pending | rerun pending | rerun pending | rerun pending |

Run: `cargo bench -p proxima-rekt --bench bench_wrk_oha_jobs --features tokio-compare`; the manifest entry requires `tokio-compare` (`bench_wrk_oha_jobs`, `tools/rekt/Cargo.toml:89-91`). `wrk` and `oha` must be on `PATH`; an absent tool prints one skip line and its arm measures nothing (`tools/rekt/benches/bench_wrk_oha_jobs.rs:267-276`). Before timing, every present arm must deliver the same request line, `GET / HTTP/1.1`, or the bench exits non-zero (`:19`). The rekt stage is paced because a stage with no `rate` on `cores = 1` sent no request until the stage ended (`:15-17`); this bench does not time that case. Every cell reads `rerun pending` until the bench runs on the current commit.

What proxima adds or lacks for this job:

- Adds: stages with a rate and a duration, several scenarios with a connection-share weight, and pass/fail thresholds (`p99`, `error_rate`) in one file (`tools/rekt/src/scenario.rs:74-82`, `:102-109`).
- Gap, the shipped example file. `tools/rekt/rek.toml` (the file the README's run command names, `tools/rekt/README.md:15`) uses a `[target.client]` table, a top-level `[request]` and a top-level `[[stage]]`. The parser's `LoadPlan` accepts `scenario`, `threshold`, `dump` and the machine knobs and is `deny_unknown_fields` (`tools/rekt/src/scenario.rs:47`, `:74-88`), and a `Scenario` requires a `url` (`tools/rekt/src/scenario.rs:111-112`). By reading, `rek.toml` does not fit that shape; the file was not run, and `git log -1 -- tools/rekt/rek.toml` shows it last changed at the history genesis, before the rebuild in `1c5db40d895`. The fixture above is the compiled form.
- Drift in a dead file: `tools/rekt/src/plan.rs` documents a `LoadPlan` with `target` and `duration_secs`, but `tools/rekt/src/lib.rs:11-13` does not declare a `plan` module, so that file is not compiled (`grep -n 'mod ' tools/rekt/src/lib.rs` lists `error`, `report`, `scenario`, `engine`, `h2load`, `h3load`).

## Answer table

| question | rekt | incumbents |
|---|---|---|
| open vs closed loop | both. A stage with no `rate` is flat out, closed loop; a stage with `rate = "N/s"` is paced open loop (`tools/rekt/src/scenario.rs:172-179`). The raw `rekt_load`, `rekt_h2`, `rekt_h3` drivers are closed loop on purpose (`tools/rekt/README.md:195-196`) | wrk and h2load: closed loop by design, upstream docs, not verified here. The tournament runs them at fixed concurrency for a duration (`tournament:41,62,308-311`). oha: not verified here |
| coordinated omission | the open loop dispatches an arrival when due, not when the last reply came back; when every connection is busy the arrival is shed into its own bucket, not delayed (`tools/rekt/src/engine.rs:512-528`). Arrival pacing is against absolute time (`tools/rekt/src/sched/mod.rs:3-8`); the naive interval pacer is kept as the baseline that decays (`tools/rekt/src/sched/pacer.rs:44-47`). A test drives a 20 ms target at 500/s and expects shed arrivals (`tools/rekt/src/engine.rs:1263-1283`) | closed-loop wrk, h2load, oha at fixed concurrency measure service time only; that is the closed-loop property. The tournament's TTFB column is a single-request `curl` because the closed-loop clients hide it (`tournament:16-17`). wrk2: not present, not compared |
| protocols | h1 (`rekt_load`), h2 over h2c (`tools/rekt/src/h2load.rs:82`), h3 over native QUIC (`tools/rekt/src/h3load.rs:74`); redis, pgwire, grpc, tcp through `proxima::Client` specs (`tools/rekt/README.md:81-85`, features `tools/rekt/Cargo.toml:28-31`) | wrk: h1 (`tools/rekt/README.md:22`). h2load: h2 and h3 (`tools/rekt/README.md:22`); an h3-capable h2load needs a QUIC build (`tournament:99-108`). oha: not verified here |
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
feature (`tools/rekt/Cargo.toml:78-81`) compares prime with tokio inside rekt.

## Run it

Targets exist as `[[example]]` entries needing `--features scheduler`
(`tools/rekt/Cargo.toml:93-119`); `bench_target` and `bench_server_axum` have no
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
| `rekt_load` (h1) | `cargo run --release --features scheduler --example rekt_load -- http://127.0.0.1:8080/ <connections_per_core> <duration_secs> <cores>` | `tools/rekt/Cargo.toml:93-95`; usage `examples/rekt_load.rs:1-8` |
| `rekt_h2` | `cargo run --release --features scheduler --example rekt_h2 -- http://127.0.0.1:8090/ 1 64 1 5` | `tools/rekt/Cargo.toml:109-111`; usage `examples/rekt_h2.rs:5-6`; args are connections per core, streams per connection, cores, seconds |
| `rekt_h3` | `cargo run --release --features scheduler --example rekt_h3 -- 127.0.0.1:8094 8 100 1 5` | `tools/rekt/Cargo.toml:117-119`; usage `examples/rekt_h3.rs:5-6` |
| servers | `bench_server`, `bench_server_h2`, `bench_server_h3`, same flags | `tools/rekt/Cargo.toml:101-115` |
| `bench_engine` (prime vs tokio inside rekt) | `cargo bench --bench bench_engine --features tokio-compare` | `tools/rekt/Cargo.toml:78-81` |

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
| latency percentile for rekt's raw closed-loop drivers | per-request `Instant` sample in `drive_replicated` (`tools/rekt/src/engine.rs:641`), as the tournament proposes (`tournament:53-55`) |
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
