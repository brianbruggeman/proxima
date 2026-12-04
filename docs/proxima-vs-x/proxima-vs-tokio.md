# proxima vs tokio

Counterpart: `prime` (per-core async runtime: inbox, reactor, executor, timer, background pool) behind the `proxima_runtime::Runtime` trait, plus the `proxima::sync` / `proxima::time` surface that mirrors `tokio::sync` / `tokio::time`. Incumbent: tokio 1.53.3 (`./Cargo.lock:6824-6825`; registry copy `<cargo registry src>/index.crates.io-1949cf8c6b5b557f/tokio-1.53.3`, cited below as `tokio/`).

Status: filled from the Linux run at commit 930bb0fcb18 (2026-12-03, i7-9700K 8 cores, Linux 7.3.5-zen1). Cells that read `rerun running` wait for a rerun that has not finished.

## Use it

Five jobs people use tokio for: run an `async fn main` service, spawn tasks and join them, pass values over a channel, bound work with a timer, and keep existing tokio code running when the runtime underneath is proxima's. Each job shows tokio's idiomatic code, then proxima's, then what to know before swapping.

How to read the blocks. Proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation is stripped and `// ...` marks lines left out, nothing else is changed. tokio blocks are the doc-comment examples in the locked registry copy (`tokio-1.53.3`, `./Cargo.lock:6824-6825`), with the `//!` or `///` markers stripped and the doctest's hidden `# ` lines omitted. No cargo ran for this page, so none of the commands below was run here; each is the command the file documents, or its `[[example]]` / `[[test]]` `required-features` entry.

### Run an `async fn main` service

tokio: `#[tokio::main]` builds a runtime and blocks on `main`; you write the accept loop and spawn one task per connection.

```rust
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let listener = TcpListener::bind("127.0.0.1:8080").await?;

    loop {
        let (mut socket, _) = listener.accept().await?;

        tokio::spawn(async move {
            // ...
        });
    }
}
```

Source: `main` (`tokio-1.53.3/src/lib.rs:281-310`; the body of the spawned task is omitted).

proxima, app form: `#[proxima::main]` boots the prime runtime. A handler is a bare `async fn`, `App::mount` registers it, `app.serve` binds and returns once accepting. There is no accept loop and no per-connection spawn to write.

```rust
#[proxima::instrument]
async fn hello(_request: Request<Bytes>) -> Result<Response<Bytes>, ProximaError> {
    Ok(Response::ok("hello, proxima\n"))
}

#[proxima::main]
async fn main() -> Result<(), ProximaError> {
    let bind = SocketAddr::from((Ipv4Addr::LOCALHOST, 8080));

    let app = App::new()?;
    app.mount("/", hello)?;

    // ...
    let server = app.serve(RunConfig::http(bind)).await?;
    println!("listening on http://{bind}");

    // ...
    server.run_until_signal().await;
    Ok(())
}
```

Source: `hello` (`examples/hello/main.rs:39-60`). Run: `cargo run --example hello --features http1-native` (the file's own doc, `examples/hello/main.rs:6`; `required-features` at `./Cargo.toml:1680`). The example is tokio-free end to end (`examples/hello/main.rs:15-18`).

proxima, listener form: `Listener::builder()` is the second front door onto the same serve path. `.any()` binds one port and classifies each connection by its leading bytes, `.accept("h2")` pins a port to one wire.

```rust
let any_server = Listener::builder()
    .bind(any_bind)
    .any()
    .handle(into_handle(ConstantOk))
    .serve()
    .await?;
// ...
let pinned_server = Listener::builder()
    .bind(pinned_bind)
    .accept("h2")
    .handle(into_handle(ConstantOk))
    .serve()
    .await?;
```

Source: `any_bind` (`examples/any_listener.rs:123-128`) and `pinned_bind` (`examples/any_listener.rs:149-154`); the handler `ConstantOk` is a `SendPipe` impl (`examples/any_listener.rs:45-58`). Run: `cargo run --example any_listener --features http1-native` (`examples/any_listener.rs:25`; `required-features` are `http1-native`, `http2`, `http-prime-deps`, `./Cargo.toml:1898`).

proxima, client side: the universal `Client` is bound to a base URL; each request names a method and a path. tokio has no HTTP client, so the incumbent half of this pairing is on the proxima-vs-reqwest and proxima-vs-hyper pages.

```rust
let client = Client::builder()
    .http(format!("http://{bind_1}"))
    .tcp()
    .build()?;
let response = client.call("GET", "/").send().await?;
assert_eq!(response.status(), 200);
```

Source: `client` (`examples/sugar_composition.rs:75-80`). Run: `cargo run --example sugar_composition --features "http1-native,tls,http3,kafka-listener,dns-listener"` (`examples/sugar_composition.rs:21`).

Picking the runtime under `#[proxima::main]`: the attribute takes `runtime` and `flavor`, so the same `main` can run on tokio.

```rust
#[proxima::main(runtime = "tokio", flavor = "multi_thread")]
async fn main() -> ExitCode {
    let ready = tokio::task::yield_now();
    ready.await;
    let computed = async { 6u32 * 7 }.await;
    assert_eq!(computed, 42);
    println!("proxima::main(tokio): computed {computed}");
    ExitCode::SUCCESS
}
```

Source: `main` (`examples/proxima_main_tokio_demo.rs:17-25`). Run: `cargo run --example proxima_main_tokio_demo` (`examples/proxima_main_tokio_demo.rs:7`; `required-features` are `macros`, `tokio`, `./Cargo.toml:1637`). The prime form is `#[proxima::main(runtime = "prime")]` (`examples/proxima_main_demo.rs:22`). On prime the body's error type must be `Send`; only tokio accepts a bare `Box<dyn std::error::Error>` (`examples/proxima_main_demo.rs:4-9`).

What proxima adds or lacks for this job:

- Adds: the accept loop, the per-connection spawn and graceful shutdown (`server.run_until_signal()`, `examples/hello/main.rs:58`) are the framework's, not yours. Two runtimes can serve in one process: `examples/multi_runtime/main.rs` runs prime and tokio listeners over one pipe and one shared counter (run: `cargo run --example multi_runtime --features "runtime-tokio tokio"`, `examples/multi_runtime/main.rs:13`; `required-features` at `./Cargo.toml:1667`).
- Lacks: a tokio `TcpListener` loop is not ported mechanically. A handler is `async fn(Request<Bytes>) -> Result<Response<Bytes>, ProximaError>` or a `SendPipe`; raw-socket work belongs in a protocol listener, not in `main`.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `prime` (`benches/bench_serve_prime_vs_tokio.rs:330`) / `tokio` (`benches/bench_serve_prime_vs_tokio.rs:318`) incumbent is the page's tokio running the same listener, not a hand-written accept loop | `HttpListenProtocol::serve` on each runtime backend, one loopback HTTP/1.1 GET round-trip with a 64 KiB body (`BODY_LEN`, `:54`). Times the serving part of the job only, not `#[tokio::main]` or `#[proxima::main]` startup. | 227.38 µs | 33.972 µs | 6.69 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

### Spawn tasks and join them

tokio: `JoinSet` owns the spawned tasks, `join_next` yields results as they finish, dropping the set aborts what is left.

```rust
let mut set = JoinSet::new();

for i in 0..10 {
    set.spawn(async move { i });
}

let mut seen = [false; 10];
while let Some(res) = set.join_next().await {
    let idx = res.unwrap();
    seen[idx] = true;
}
```

Source: `set` (`tokio-1.53.3/src/task/join_set.rs:36-46`).

proxima: `proxima::task::JoinSet` has the same shape. Its test is the smallest compiled use:

```rust
#[proxima::test(runtime = "tokio")]
async fn spawn_then_join_next_returns_value() {
    let mut set: JoinSet<u32> = JoinSet::new();
    set.spawn(async { 42 });
    let outcome = set.join_next().await.expect("one in flight");
    assert_eq!(outcome.expect("not cancelled"), 42);
    assert!(set.is_empty());
}
```

Source: `spawn_then_join_next_returns_value` (`proxima-primitives/src/sync/task.rs:136-143`). This is a unit test in a library file, so the command is `cargo test -p proxima-primitives --features runtime-tokio spawn_then_join_next_returns_value`; the `runtime-tokio` feature is the `cfg` on that module (`proxima-primitives/src/sync/task.rs:12-20` describes both backings).

For fire-and-forget on the runtime itself, `RuntimeExt::spawn` puts a future on the current core, and `.core(..).spawn(..)` picks a core and surfaces back-pressure as `SpawnError`:

```rust
erased.core(CoreId(0)).spawn(async {}).expect("chosen core");
```

Source: `erased` (`proxima-runtime/src/ext.rs:356-357`). Run: `cargo test -p proxima-runtime builder_is_reachable_through_a_trait_object`.

What proxima adds or lacks for this job:

- Adds: a cross-core spawn can say no. `spawn_on_core` returns `SpawnError::InboxFull` or `Disconnected` and consumes the future (`proxima-runtime/src/lib.rs:166-168`, `:287-297`); tokio's `spawn` never refuses.
- Lacks: a free function `proxima::spawn(..)` that returns a `JoinHandle`. `spawn` (`proxima-runtime/src/ext.rs:52-57`) in the `RuntimeExt` trait returns `()`, and the awaitable results are `JoinSet::join_next` and the background pool's `BackgroundHandle`. The grep run for this page, `grep -rn 'pub fn spawn\b\|pub fn spawn<\|pub fn spawn_local' src proxima-runtime/src proxima-primitives/src proxima-core/src prime/src`, found only `JoinSet::spawn` (`proxima-primitives/src/sync/task.rs:89`, `:259`), the rayon pool's `spawn` (`proxima-runtime/src/background_rayon.rs:60`), the `OnCore` and `Blocking` terminals (`proxima-runtime/src/ext.rs:174`, `:247`) and `spawn_local` on prime's executor (`prime/src/core/local_executor.rs:344`).
- Lacks: without the `runtime-tokio` feature `JoinSet` is not an executor task set. The portable backing is one OS thread per spawned task running `futures::executor::block_on`, and `abort_all` only stops waiting (`proxima-primitives/src/sync/task.rs:12-20`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `prime` (`benches/bench_spawn_burst.rs:215`) / `tokio_per_core` (`benches/bench_spawn_burst.rs:203`) `spawn_burst_1k`; incumbent is N pinned current-thread tokio runtimes with flume dispatch, not a multi-thread `tokio::spawn` | one producer thread spawns 1000 tasks across 2 cores through `spawn_on_core`, then waits for completion. The spawn half of the job; no `JoinSet` on either side. | 254.66 µs | 286.50 µs | 0.89 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 20 |
| `prime_typed` (`benches/bench_spawn_burst.rs:226`) / `tokio_per_core` (`benches/bench_spawn_burst.rs:203`) `spawn_burst_1k`, typed spawn path; same incumbent note | the same 1000-task burst through proxima's typed spawn. | 101.47 µs | 286.50 µs | 0.35 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 20 |
| `prime` (`benches/bench_spawn_burst.rs:215`) / `tokio_per_core` (`benches/bench_spawn_burst.rs:203`) `spawn_burst_10k`; same incumbent note | the same shape at 10,000 spawns. | 2.0858 ms | 2.7553 ms | 0.76 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 20 |
| `prime_typed` (`benches/bench_spawn_burst.rs:226`) / `tokio_per_core` (`benches/bench_spawn_burst.rs:203`) `spawn_burst_10k`, typed; same incumbent note | the 10,000-spawn shape through the typed path. | 999.82 µs | 2.7553 ms | 0.36 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 20 |
| `prime` (`benches/bench_spawn_burst.rs:292`) / `tokio_per_core` (`benches/bench_spawn_burst.rs:280`) `spawn_fanin_1`; same incumbent note | N producer threads each spawn 1000 tasks concurrently. N=1. | 303.97 µs | 326.74 µs | 0.93 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 20 |
| `prime` (`benches/bench_spawn_burst.rs:292`) / `tokio_per_core` (`benches/bench_spawn_burst.rs:280`) `spawn_fanin_2` | the same, N=2. | 356.63 µs | 517.87 µs | 0.69 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 20 |
| `prime` (`benches/bench_spawn_burst.rs:292`) / `tokio_per_core` (`benches/bench_spawn_burst.rs:280`) `spawn_fanin_4` | the same, N=4. | 1.6659 ms | 988.62 µs | 1.69 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 20 |
| `prime` (`benches/bench_spawn_burst.rs:292`) / `tokio_per_core` (`benches/bench_spawn_burst.rs:280`) `spawn_fanin_8` | the same, N=8. | 5.2983 ms | 2.0491 ms | 2.59 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 20 |
| `proxima_runtime` (`benches/bench_runtime_swap.rs:95`) / `tokio_per_core` (`benches/bench_runtime_swap.rs:83`) `runtime_swap_cross_core_spawn`; same incumbent note | 1000 cross-core spawns (`TASKS_PER_TRIAL`, `:45`) over 2 cores through the `Runtime` trait, spawn and complete. | 267.42 µs | 285.36 µs | 0.94 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `tokio_join_set_via_newtype` (`benches/bench_task_join_set_parity.rs:121`) / `tokio_join_set_raw` (`benches/bench_task_join_set_parity.rs:104`) `task_join_set_newtype_overhead`; incumbent is the page's `tokio::task::JoinSet` | 100 short futures (5 yields each) spawned into the set and drained on a current-thread tokio runtime. The proxima arm is a newtype over tokio's set only when the run resolves `runtime-tokio`; this run's feature set was `tokio`. | 58.554 µs | 58.564 µs | 1.00 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `tokio_join_set_via_newtype` (`benches/bench_task_join_set_parity.rs:168`) / `tokio_join_set_raw` (`benches/bench_task_join_set_parity.rs:153`) `task_join_set_pipeline_drain`; same incumbent note | 5 tasks sleeping 50 ms in parallel, then drain the set. | 51.167 ms | 51.182 ms | 1.00 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 20 |
| `tokio_join_set_via_newtype` (`benches/bench_task_join_set_parity.rs:303`) / `tokio_join_set_raw` (`benches/bench_task_join_set_parity.rs:299`) `task_join_set_abort_on_drop`; same incumbent note | 3 long-running tasks, set dropped at 100 ms. Times the abort-on-drop path, not a join. | 107.25 ms | 107.20 ms | 1.00 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 10 |

### Channels

tokio: `tokio::sync::mpsc::channel(cap)`; clone the sender per producer.

```rust
let (tx, mut rx) = mpsc::channel(100);

tokio::spawn(async move {
    for i in 0..10 {
        let res = some_computation(i).await;
        tx.send(res).await.unwrap();
    }
});

while let Some(res) = rx.recv().await {
    println!("got = {}", res);
}
```

Source: `rx` (`tokio-1.53.3/src/sync/mod.rs:112-123`).

proxima: `proxima::sync::mpsc` mirrors the tokio shape, bounded and unbounded, and is backed by `async-channel`, not by a tokio type (`proxima-primitives/src/sync/mpsc.rs:1-6`). It needs the `sync-wrappers` feature (`./Cargo.toml:580`).

```rust
fn bounded_send_recv_roundtrips() {
    let (sender, mut receiver) = channel::<u32>(4);
    block_on(async move {
        sender.send(7).await.expect("send");
        assert_eq!(receiver.recv().await, Some(7));
    });
}
```

Source: `bounded_send_recv_roundtrips` (`proxima-primitives/src/sync/mpsc.rs:239-245`). Unbounded, where `send` is synchronous:

```rust
fn unbounded_send_recv_roundtrips() {
    let (sender, mut receiver) = unbounded_channel::<u32>();
    sender.send(42).expect("send");
    block_on(async move {
        assert_eq!(receiver.recv().await, Some(42));
    });
}
```

Source: `unbounded_send_recv_roundtrips` (`proxima-primitives/src/sync/mpsc.rs:302-308`). Run: `cargo test -p proxima-primitives send_recv_roundtrips`.

What proxima adds or lacks for this job:

- Lacks: `reserve`, `send_timeout`, `try_recv`, `recv_many`, `WeakSender` and capacity introspection are not shimmed; the file lists each with its workaround (`proxima-primitives/src/sync/mpsc.rs:16-51`). A capacity of 0 is raised to 1 (`proxima-primitives/src/sync/mpsc.rs:164`).
- Same: `proxima::sync` also carries `oneshot`, `watch`, `broadcast`, `Notify`, `Mutex`, `RwLock` and `Semaphore` (`./Cargo.toml:573-577`). The flume and crossbeam comparison is on proxima-vs-flume-crossbeam.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima` (`benches/bench_inbox.rs:131`) / `tokio_mpsc` (`benches/bench_inbox.rs:197`) `inbox_spsc_throughput`; proxima side is prime's inbox lane, not the `proxima::sync::mpsc` the code blocks show | one producer thread sends 20,000 items (`ITEMS_PER_TRIAL`, `:39`) through a capacity-1024 (`CAPACITY`, `:38`) bounded queue to one consumer. Times a bounded send and receive only; no bench times `proxima::sync::mpsc` against tokio's. | 256.74 µs | 2.5844 ms | 0.10 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `proxima` (`benches/bench_inbox.rs:232`) / `tokio_mpsc` (`benches/bench_inbox.rs:289`) `inbox_mpsc_fanin_4`; same proxima-side note | 4 producer threads into one consumer, capacity 1024. | 170.24 µs | 3.2461 ms | 0.05 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `proxima` (`benches/bench_inbox.rs:232`) / `tokio_mpsc` (`benches/bench_inbox.rs:289`) `inbox_mpsc_fanin_8` | 8 producers into one consumer. | 596.71 µs | 3.1491 ms | 0.19 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `proxima` (`benches/bench_inbox.rs:232`) / `tokio_mpsc` (`benches/bench_inbox.rs:289`) `inbox_mpsc_fanin_16` | 16 producers into one consumer. | 698.22 µs | 3.2146 ms | 0.22 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `proxima` (`benches/bench_inbox.rs:232`) / `tokio_mpsc` (`benches/bench_inbox.rs:289`) `inbox_mpsc_fanin_32` | 32 producers into one consumer. | 2.0989 ms | 3.4950 ms | 0.60 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |

### Timers and timeouts

tokio: `tokio::time::timeout(duration, future)` returns `Err(Elapsed)` if the timer fires first.

```rust
let (tx, rx) = oneshot::channel();

// Wrap the future with a `Timeout` set to expire in 10 milliseconds.
if let Err(_) = timeout(Duration::from_millis(10), rx).await {
    println!("did not receive value within 10 ms");
}
```

Source: `oneshot` (`tokio-1.53.3/src/time/timeout.rs:58-64`; the hidden `tx.send(())` line between 58 and 61 is omitted).

proxima: `proxima::time` is `proxima_core::time` re-exported (`src/lib.rs:208`) and always on. `timeout`, `sleep` and `interval` have tokio's signatures (`proxima-core/src/time/mod.rs:131`, `:86`, `:161`). The compiled uses are a bench and an example:

```rust
let fut = futures_timer::Delay::new(Duration::from_micros(sleep_us));
let outcome = proxima::time::timeout(TIMEOUT_DURATION, fut).await;
```

Source: `outcome` (`benches/bench_time_instant_parity.rs:100-101`). Run: `cargo bench --bench bench_time_instant_parity --features sync-wrappers` (`./Cargo.toml:2209-2211`). The same bench's tokio arm is `tokio::time::timeout(TIMEOUT_DURATION, fut)` over `tokio::time::sleep`.

```rust
sleep(Duration::from_millis(20)).await;
```

Source: `sleep` (`examples/any_listener.rs:95`; imported from `proxima::time` at `examples/any_listener.rs:39`). Run: the `any_listener` command above.

```rust
let mut interval =
    proxima::time::interval(Duration::from_millis(MAINTENANCE_PERIOD_MS));
for _ in 0..MAINTENANCE_TICKS {
    interval.next().await;
```

Source: `interval` (`benches/bench_time_interval_parity.rs:94-98`). Run: `cargo bench --bench bench_time_interval_parity --features sync-wrappers` (`./Cargo.toml:2214-2216`).

What proxima adds or lacks for this job:

- Adds: the timer backend is chosen at build time and bound as one `&'static dyn Driver` (`proxima-core/src/time/mod.rs:1-8`), so the same `timeout` works on prime's per-core wheel, a host thread or a mock clock; tokio's timer needs a tokio runtime (`tokio-1.53.3/src/time/timeout.rs:73-79`).
- Lacks: an example using `proxima::time::timeout` with a proxima-native sleep future. The one compiled `timeout` call wraps a `futures_timer::Delay`. `grep -rn 'time::timeout(' tests proxima-core/src/time src` finds only `tokio::time::timeout` call sites.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima` (`benches/bench_timer.rs:77`) / `tokio_time` (`benches/bench_timer.rs:90`) `timer_register_throughput`; proxima side is prime's `TimerWheel`, not `proxima::time::timeout` | register 10,000 timers (`ITEMS_PER_TRIAL`, `:42`) and drop them undriven. Times registration only, the setup half of `sleep` and `timeout`. | 46.947 µs | 324.02 µs | 0.14 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `proxima` (`benches/bench_timer.rs:132`) / `tokio_time_joinall` (`benches/bench_timer.rs:152`) `timer_drain_throughput`; proxima side is `TimerWheel::advance`, incumbent is `sleep_until` plus `join_all` on a current-thread runtime | register 10,000 timers and fire them all. The bench file marks this group as favoring the incumbent's design point, and the two arms drive expiry differently, so read the ratio (below 0.01) as direction, not as a per-timer cost. | 25.907 µs | 131.07 ms | <0.01 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `proxima_time_timeout` (`benches/bench_time_instant_parity.rs:83`) / `tokio_time_timeout` (`benches/bench_time_instant_parity.rs:112`) `time_parity_w1_timeout_backstop` | `proxima::time::timeout` against `tokio::time::timeout`, the call the job's first block shows. | rerun running | rerun running | rerun running | rerun running | rerun running | rerun running | rerun running |
| `proxima_time_sleep_until_via_sleep` (`benches/bench_time_instant_parity.rs:165`) / `tokio_time_sleep_until` (`benches/bench_time_instant_parity.rs:214`) `time_parity_w2_sleep_until_quiesce` | `sleep_until` against tokio's `sleep_until`; proxima's goes through `sleep`. | rerun running | rerun running | rerun running | rerun running | rerun running | rerun running | rerun running |
| `proxima_time_interval_stream` (`benches/bench_time_interval_parity.rs:90`) / `tokio_time_interval_skip` (`benches/bench_time_interval_parity.rs:104`) `interval_maintenance_50ms_x20`, skip arm | proxima's `interval` stream against tokio's `interval` with skip missed-tick behavior, 20 ticks at 50 ms. | rerun running | rerun running | rerun running | rerun running | rerun running | rerun running | rerun running |
| `proxima_time_interval_stream` (`benches/bench_time_interval_parity.rs:90`) / `tokio_time_interval_burst` (`benches/bench_time_interval_parity.rs:121`) `interval_maintenance_50ms_x20`, burst arm | the same 20 ticks against tokio's burst behavior. | rerun running | rerun running | rerun running | rerun running | rerun running | rerun running | rerun running |
| `proxima_time_interval_stream` (`benches/bench_time_interval_parity.rs:154`) / `tokio_time_interval_skip` (`benches/bench_time_interval_parity.rs:167`) `interval_slow_consumer_50ms_x5`, skip arm | 5 ticks at 50 ms with a slow consumer. | rerun running | rerun running | rerun running | rerun running | rerun running | rerun running | rerun running |
| `proxima_time_interval_stream` (`benches/bench_time_interval_parity.rs:154`) / `tokio_time_interval_burst` (`benches/bench_time_interval_parity.rs:181`) `interval_slow_consumer_50ms_x5`, burst arm | the same slow-consumer case against tokio's burst behavior. | rerun running | rerun running | rerun running | rerun running | rerun running | rerun running | rerun running |
| `proxima_time_interval_stream` (`benches/bench_time_interval_parity.rs:208`) / `tokio_time_interval` (`benches/bench_time_interval_parity.rs:220`) `interval_tight_10ms_x100` | 100 ticks at 10 ms. | rerun running | rerun running | rerun running | rerun running | rerun running | rerun running | rerun running |

### Run existing tokio code under proxima

The job: keep `tokio::spawn`, `tokio::time::sleep` and `tokio::sync` calls while the host runtime is prime. A vanilla prime worker has no tokio context, so `tokio::spawn` would panic. The compat mode gives each worker a sister tokio current-thread runtime and enters its handle for life. The test that proves it builds the runtime with `.tokio_compat()` and calls plain `tokio::spawn` from a prime task:

```rust
fn tokio_spawn_inside_prime_task_runs_to_completion_via_compat() {
    let runtime = PrimeRuntime::builder()
        .cores(2)
        .background_inline()
        .tokio_compat()
        .build()
        .expect("build prime-tokio-compat");
    // ...
    runtime
        .spawn_on_core(
            CoreId(0),
            Box::pin(async move {
                // ...
                let join = tokio::spawn({
                    let counter = counter_for_outer.clone();
                    async move {
                        // ...
                        tokio::time::sleep(Duration::from_millis(5)).await;
                        counter.fetch_add(1, Ordering::AcqRel);
                    }
                });
                // ...
                let _ = join.await;
                done_for_outer.store(1, Ordering::Release);
            }),
        )
        .expect("spawn on prime-tokio-compat");
    // ...
}
```

Source: `tokio_spawn_inside_prime_task_runs_to_completion_via_compat` (`tests/units/prime_tokio_compat.rs:72-122`). Run: `cargo test --test units --features "macros,prime-tokio-compat" tokio_spawn_inside_prime_task_runs_to_completion_via_compat` (`./Cargo.toml:2047-2048` for the `units` test, `tests/units.rs:10-11` for the module, `tests/units/prime_tokio_compat.rs:28` for the `prime-tokio-compat` gate). The rollup feature is `prime-tokio-compat` (`./Cargo.toml:1090`); `prime-tokio-compat-inverted` (`./Cargo.toml:1104`) gives each worker its own sister runtime that the prime executor ticks inside `block_on`, so `tokio::spawn` from a prime task is local (`prime/src/os/core_shard.rs:1211`).

You do not call `new_with_tokio_compat` yourself on the app path: with `serve-prime`, `runtime-prime-reactor` and `tokio` on, `App` selects it (`src/app.rs:205-211`), and without `tokio` it uses the plain prime runtime, so tokio calls in pipes then need `--features tokio` (`src/app.rs:214-216`). The bench wrapper that measures the compat cost is `scripts/bench-tokio-compat.sh`, described in Run it below.

What proxima adds or lacks for this job:

- Adds: existing tokio code keeps compiling and running; the swap is a constructor flag, not a rewrite.
- Lacks: it is not free. The nested scheduler is the expected cost of `spawn`, measured by `bench_runtime_compat` workload W1 (`benches/bench_runtime_compat.rs:17`); the Measured table below is empty until the rerun.
- Background: the cost write-up is `docs/runtime-prime/compat-mode-tradeoffs.md` and the raw bench logs are under `docs/runtime-prime/bench-logs/`; the original plan log those comments once cited was not carried into this repository.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `prime_tokio_compat` (`benches/bench_runtime_compat.rs:257`) / `tokio_per_core` (`benches/bench_runtime_compat.rs:233`) `w1_per_core_spawn`; incumbent is tokio running natively, N current-thread runtimes (one per core) | the per-core spawn workload on prime with the tokio compat sister runtime against tokio itself. The compat cost on the spawn path. | 3.8512 ms | 3.5400 ms | 1.09 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| `prime_tokio_compat_batched` (`benches/bench_runtime_compat.rs:276`) / `tokio_per_core` (`benches/bench_runtime_compat.rs:233`) `w1_per_core_spawn`, batched compat arm | the same workload through the batched compat arm. | 2.8148 ms | 3.5400 ms | 0.80 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| `prime_tokio_compat_inverted` (`benches/bench_runtime_compat.rs:295`) / `tokio_per_core` (`benches/bench_runtime_compat.rs:233`) `w1_per_core_spawn`, inverted compat arm (feature `prime-tokio-compat-inverted`) | the same workload through the inverted compat arm. | 450.16 µs | 3.5400 ms | 0.13 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| `prime_tokio_compat` (`benches/bench_runtime_compat.rs:416`) / `tokio_per_core` (`benches/bench_runtime_compat.rs:392`) `w4_mutex_contention` | `tokio::sync::Mutex` contention under compat against native tokio. | 51.906 ms | 47.651 ms | 1.09 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| `prime_tokio_compat` (`benches/bench_runtime_compat.rs:766`) / `tokio_per_core` (`benches/bench_runtime_compat.rs:734`) `w2_h2_fanin` | h2 multi-stream fan-in under compat against native tokio. | 174.58 µs | 170.56 µs | 1.02 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| `prime_tokio_compat` (`benches/bench_runtime_compat.rs:819`) / `tokio_per_core` (`benches/bench_runtime_compat.rs:799`) `w3_streaming_response` | streaming response throughput under compat against native tokio. | 62.809 µs | 63.925 µs | 0.98 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| `prime_tokio_compat` (`benches/bench_runtime_compat.rs:866`) / `tokio_per_core` (`benches/bench_runtime_compat.rs:846`) `w5_single_stream_get` | a single-stream simple GET under compat against native tokio. | 28.338 µs | 28.951 µs | 0.98 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| `prime_tokio_compat_inverted` (`benches/bench_runtime_compat.rs:881`) / `tokio_per_core` (`benches/bench_runtime_compat.rs:846`) `w5_single_stream_get`, inverted compat arm | the same GET through the inverted compat arm. | 29.694 µs | 28.951 µs | 1.03 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| `proxima_prime_compat` (`benches/bench_compat_libraries.rs:647`) / `proxima_default_tokio` (`benches/bench_compat_libraries.rs:633`) `compat_libs_single_stream`; both arms are proxima's h2 server, the incumbent hosts it on default tokio | a single-stream request to proxima's server hosted on prime with compat against the same server on tokio. | 26.122 µs | 27.435 µs | 0.95 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| `proxima_prime_compat` (`benches/bench_compat_libraries.rs:735`) / `proxima_default_tokio` (`benches/bench_compat_libraries.rs:721`) `compat_libs_h2_fanin`; same note | h2 fan-in against the same pair of hosts. | 160.92 µs | 160.51 µs | 1.00 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| `proxima_prime_compat` (`benches/bench_compat_libraries.rs:1222`) / `proxima_multi_thread` (`benches/bench_compat_libraries.rs:1208`) `compat_libs_multicore_fanin`; same note, incumbent on multi-thread tokio | multicore h2 fan-in against the same pair of hosts. | 105.92 µs | 101.73 µs | 1.04 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |

## Answer table

One row per question. "n/a" in the tokio column means the question has no tokio-side answer.

| question | proxima | tokio 1.53.3 |
|---|---|---|
| how does the runtime schedule tasks | per-core, shared-nothing: one executor per worker, cross-core spawn through each core's per-producer SPSC inbox (`prime/src/os/runtime.rs:5-7`, `prime/src/core/inbox.rs:1-4`); futures from `spawn_on_current_core` are `!Send` and stay on their core (`proxima-runtime/src/lib.rs:272-281`) | multi-thread flavor is a work-stealing pool (`tokio-1.53.3/src/runtime/scheduler/multi_thread/mod.rs:51`); `Builder::new_current_thread` is the single-thread flavor (`tokio-1.53.3/src/runtime/builder.rs:261`) |
| does a cross-core spawn push back when the target is full | yes: `spawn_on_core` returns `SpawnError::InboxFull` or `Disconnected` (`proxima-runtime/src/lib.rs:166-168`) and consumes the future on `Err` (`:287-297`) | upstream docs, not verified here |
| are workers pinned to cores | no by default: workers float unless the builder sets affinity (`prime/src/os/runtime.rs:41-49`) | n/a |
| can tokio be the engine under proxima code | yes: `TokioPerCoreRuntime`, N current-thread tokio runtimes, one pinned per core, "no work-stealing on the chain" (`proxima-runtime/src/tokio/mod.rs:1-2`); feature `tokio` (`proxima-runtime/Cargo.toml:34`); umbrella feature `runtime-tokio` (`./Cargo.toml:1002`) swaps the `Runtime` impl under proxima code | not a tokio type; built on `Builder::new_current_thread` |
| does the default `proxima` build link tokio | no: default build links zero tokio; tokio is opt-in (`docs/runtime-coupling.md:3-9`); features `tokio` (`./Cargo.toml:716`) and `runtime-tokio` (`./Cargo.toml:1002`) | n/a |
| can tokio code run on prime | yes, with compat: features `prime-tokio-compat` (`./Cargo.toml:1090-1098`) and `prime-tokio-compat-inverted` (`./Cargo.toml:1104-1107`); crate-level `prime/prime-tokio-compat` (`prime/Cargo.toml:159`); constructors `PrimeRuntime::new_with_tokio_compat` (`prime/src/os/runtime.rs:109`) and `new_with_tokio_compat_inverted` (`:63`) | without compat, tokio APIs panic inside a prime task: no current runtime (`prime/src/os/tokio_compat.rs:3-8`) |
| how does compat work | per prime core, one sister tokio current-thread runtime on its own OS thread; `Handle::enter()` held on the worker so `tokio::spawn` / `tokio::time` find a runtime; `tokio::spawn` runs on the sister thread (`prime/src/os/tokio_compat.rs:10-28`). Inverted: the worker owns the sister and ticks prime inside `block_on`, so `tokio::spawn` is local (`prime/src/os/runtime.rs:52-62`) | n/a |
| what does compat cost | one extra OS thread and one tokio runtime per core (`prime/src/os/tokio_compat.rs:29-39`) | n/a |
| where does blocking work go | `BackgroundPool` trait (`proxima-runtime/src/lib.rs:134`); prime's pool is a shared `crossbeam_deque::Injector`, no per-worker deques (`prime/src/os/background.rs:1-4`) | `spawn_blocking` (`tokio-1.53.3/src/task/blocking.rs:220`) |
| is there a `tokio::sync` equivalent | `proxima::sync`: Mutex, RwLock, Semaphore, Notify, OnceCell, mpsc, watch, broadcast, oneshot (`proxima-primitives/src/sync/mod.rs:34-72`, `:85-96`), backed by futures / async-lock / event-listener / async-broadcast, no tokio (`:1-5`) | the originals |
| is there a `tokio::time` equivalent | `proxima::time`: `sleep`, `sleep_until`, `timeout`, `timeout_at`, `interval` (`proxima-core/src/time/mod.rs:86,94,131,146,161`); re-exported unconditionally (`src/lib.rs:208`) | the originals |
| is there a `tokio::task::JoinSet` equivalent | `proxima::task::JoinSet`: under `runtime-tokio` a newtype over `tokio::task::JoinSet`; without it a portable one-OS-thread-per-task backing (`proxima-primitives/src/sync/task.rs:12-20,60-61,63-78`) | `tokio::task::JoinSet` |
| what gates `proxima::sync` | `proxima::sync` is re-exported only under `sync-wrappers` (`src/lib.rs:215-216`); the feature itself only adds `futures-timer` (`./Cargo.toml:580-582`) | n/a |
| does the runtime trait crate work without std | yes: `proxima-runtime` is `no_std` without `std` (`proxima-runtime/src/lib.rs:8`); feature `alloc` adds the `Runtime` trait (`proxima-runtime/README.md:33`) | tokio 1.53.3 has no `no_std` or `alloc` feature: grep `no_std\|no-std\|alloc` over `tokio/Cargo.toml` and `tokio-1.53.3/src/lib.rs` returns no hit |
| does prime work without std or a heap | `alloc` tier (`prime/Cargo.toml:83`); `wasm` feature = executor + inbox (`prime/Cargo.toml:146`); `runtime-prime-inbox-const` is the heap-free floor (`prime/Cargo.toml:85-90`, `prime/README.md:46`). CI gate that the floor links no tokio: `scripts/tokio-free-floor.sh:1-6` | see the row above |


## Measured

Every cell is filled by the rerun: no cell on this page comes from an earlier run. Each row is one bench arm pair that exists in the tree today, with the `file:line` of both arms. Ratio is proxima over tokio, computed from the two value cells of the same row after the rerun. "better" says which direction wins for that row, so a ratio is never read without it. The date, machine, commit and runs cells come from the provenance block that the wrapper script writes (see Run it) or, for the criterion rows, from the run that fills the row.

Reading notes that hold regardless of numbers:

- Arms named `prime`, `prime_typed`, `proxima`, `proxima_runtime` and `proxima_sync_*` are proxima's side. `tokio_per_core` is `TokioPerCoreRuntime` (N current-thread tokio runtimes, one per core), not a multi-thread tokio.
- `prime_tokio_compat` and `prime_tokio_compat_batched` need feature `prime-tokio-compat`; `prime_tokio_compat_inverted` needs `prime-tokio-compat-inverted` (`./Cargo.toml:1090-1107`; the second feature implies the first). The `scripts/bench-tokio-compat.sh` feature list (`:20`) carries both `prime-tokio-compat` and `prime-tokio-compat-inverted`, so the inverted arms compile under that script. The `scripts/bench-proxima-runtimes.sh` feature list (`:21`) has `prime-tokio-compat` only, so its `bench_runtime_compat` step builds without the inverted arms (the bench gates them on `prime-tokio-compat-inverted`, `benches/bench_runtime_compat.rs:199`).
- In `bench_compat_libraries` the arms are named `<library>_<runtime>`. This page only pairs the `proxima_*` arms with each other (prime compat against a tokio runtime); the proxima-against-hyper and proxima-against-pingora pairs of the same arms are on the hyper and pingora pages.
- In the `*_parity` benches `proxima_sync_*` and `proxima_time_*` are proxima's `proxima::sync` / `proxima::time` types. For `bench_task_join_set_parity` the proxima arm `tokio_join_set_via_newtype` builds `proxima_primitives::sync::task::JoinSet` (`benches/bench_task_join_set_parity.rs:64`), which is a newtype over `tokio::task::JoinSet` only under `runtime-tokio` and a one-OS-thread-per-task backing otherwise (answer table, JoinSet row). That bench's `required-features` is `tokio`, not `runtime-tokio` (`./Cargo.toml:2221`), so which backing the arm builds depends on the features the run resolves; the rerun records the feature set next to the row. The bench's own module doc calls the proxima arm a local shim (`benches/bench_task_join_set_parity.rs:3`); the import at `benches/bench_task_join_set_parity.rs:64` is the source of truth.
- `bench_time_interval_parity` has two tokio arms per group (`tokio_time_interval_skip` and `tokio_time_interval_burst`, the missed-tick behaviors); each gets a row.
- `bench_background_pool` also carries `tokio_spawn_blocking` as a control arm in each group. The proxima-against-`rayon` rows of that bench are on the rayon page.

### Runtime pieces (prime vs tokio)

| workload | proxima arm | incumbent arm | proxima | incumbent | ratio (proxima/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| inbox_spsc_throughput | `proxima` (`benches/bench_inbox.rs:131`) | `tokio_mpsc` (`benches/bench_inbox.rs:197`) | 256.74 µs | 2.5844 ms | 0.10 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| inbox_mpsc_fanin_4 | `proxima` (`benches/bench_inbox.rs:232`) | `tokio_mpsc` (`benches/bench_inbox.rs:289`) | 170.24 µs | 3.2461 ms | 0.05 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| inbox_mpsc_fanin_8 | `proxima` (`benches/bench_inbox.rs:232`) | `tokio_mpsc` (`benches/bench_inbox.rs:289`) | 596.71 µs | 3.1491 ms | 0.19 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| inbox_mpsc_fanin_16 | `proxima` (`benches/bench_inbox.rs:232`) | `tokio_mpsc` (`benches/bench_inbox.rs:289`) | 698.22 µs | 3.2146 ms | 0.22 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| inbox_mpsc_fanin_32 | `proxima` (`benches/bench_inbox.rs:232`) | `tokio_mpsc` (`benches/bench_inbox.rs:289`) | 2.0989 ms | 3.4950 ms | 0.60 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| timer_register_throughput | `proxima` (`benches/bench_timer.rs:77`) | `tokio_time` (`benches/bench_timer.rs:90`) | 46.947 µs | 324.02 µs | 0.14 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| timer_drain_throughput | `proxima` (`benches/bench_timer.rs:132`) | `tokio_time_joinall` (`benches/bench_timer.rs:152`) | 25.907 µs | 131.07 ms | <0.01 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| reactor_wake_latency | `proxima` (`benches/bench_reactor.rs:102`) | `tokio_unix` (`benches/bench_reactor.rs:124`) | 1.2110 µs | 2.1074 µs | 0.57 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| local_exec_ready_throughput | `proxima` (`benches/bench_local_executor.rs:60`) | `tokio_localset` (`benches/bench_local_executor.rs:81`) | 284.00 µs | 1.5009 ms | 0.19 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| local_exec_yield_pingpong | `proxima` (`benches/bench_local_executor.rs:140`) | `tokio_localset` (`benches/bench_local_executor.rs:155`) | 112.00 µs | 902.16 µs | 0.12 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| spawn_burst_1k | `prime` (`benches/bench_spawn_burst.rs:215`) | `tokio_per_core` (`benches/bench_spawn_burst.rs:203`) | 254.66 µs | 286.50 µs | 0.89 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 20 |
| spawn_burst_1k | `prime_typed` (`benches/bench_spawn_burst.rs:226`) | `tokio_per_core` (`benches/bench_spawn_burst.rs:203`) | 101.47 µs | 286.50 µs | 0.35 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 20 |
| spawn_burst_10k | `prime` (`benches/bench_spawn_burst.rs:215`) | `tokio_per_core` (`benches/bench_spawn_burst.rs:203`) | 2.0858 ms | 2.7553 ms | 0.76 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 20 |
| spawn_burst_10k | `prime_typed` (`benches/bench_spawn_burst.rs:226`) | `tokio_per_core` (`benches/bench_spawn_burst.rs:203`) | 999.82 µs | 2.7553 ms | 0.36 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 20 |
| spawn_sustained_10k_per_sec | `prime` (`benches/bench_spawn_burst.rs:260`) | `tokio_per_core` (`benches/bench_spawn_burst.rs:247`) | 500.00 ms | 500.00 ms | 1.00 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| spawn_fanin_1 | `prime` (`benches/bench_spawn_burst.rs:292`) | `tokio_per_core` (`benches/bench_spawn_burst.rs:280`) | 303.97 µs | 326.74 µs | 0.93 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 20 |
| spawn_fanin_2 | `prime` (`benches/bench_spawn_burst.rs:292`) | `tokio_per_core` (`benches/bench_spawn_burst.rs:280`) | 356.63 µs | 517.87 µs | 0.69 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 20 |
| spawn_fanin_4 | `prime` (`benches/bench_spawn_burst.rs:292`) | `tokio_per_core` (`benches/bench_spawn_burst.rs:280`) | 1.6659 ms | 988.62 µs | 1.69 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 20 |
| spawn_fanin_8 | `prime` (`benches/bench_spawn_burst.rs:292`) | `tokio_per_core` (`benches/bench_spawn_burst.rs:280`) | 5.2983 ms | 2.0491 ms | 2.59 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 20 |
| runtime_swap_cross_core_spawn | `proxima_runtime` (`benches/bench_runtime_swap.rs:95`) | `tokio_per_core` (`benches/bench_runtime_swap.rs:83`) | 267.42 µs | 285.36 µs | 0.94 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| serve (h1, `bench_serve_prime_vs_tokio`) | `prime` (`benches/bench_serve_prime_vs_tokio.rs:330`) | `tokio` (`benches/bench_serve_prime_vs_tokio.rs:318`) | 227.38 µs | 33.972 µs | 6.69 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| bg_pool_tiny_jobs (blocking offload) | `proxima_typed` (`benches/bench_background_pool.rs:96`) | `tokio_spawn_blocking` (`benches/bench_background_pool.rs:202`) | rerun running | rerun running | rerun running | lower | rerun running | rerun running | rerun running | rerun running |
| bg_pool_cpu_imbalanced (blocking offload) | `proxima_typed` (`benches/bench_background_pool.rs:309`) | `tokio_spawn_blocking` (`benches/bench_background_pool.rs:397`) | rerun running | rerun running | rerun running | lower | rerun running | rerun running | rerun running | rerun running |
| bg_pool_latency (blocking offload) | `proxima_typed` (`benches/bench_background_pool.rs:470`) | `tokio_spawn_blocking` (`benches/bench_background_pool.rs:543`) | 888.53 µs | 884.91 µs | 1.00 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_multi_producer (blocking offload) | `proxima_typed` (`benches/bench_background_pool.rs:627`) | `tokio_spawn_blocking` (`benches/bench_background_pool.rs:739`) | 1.3581 ms | 506.46 µs | 2.68 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |

### Compat cost (proxima on prime+compat vs proxima on tokio)

| workload | proxima arm | incumbent arm | proxima | incumbent | ratio (proxima/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| w1_per_core_spawn | `prime` (`benches/bench_runtime_compat.rs:245`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:233`) | 1.1269 ms | 3.5400 ms | 0.32 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| w1_per_core_spawn | `prime_tokio_compat` (`benches/bench_runtime_compat.rs:257`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:233`) | 3.8512 ms | 3.5400 ms | 1.09 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| w1_per_core_spawn | `prime_tokio_compat_batched` (`benches/bench_runtime_compat.rs:276`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:233`) | 2.8148 ms | 3.5400 ms | 0.80 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| w1_per_core_spawn | `prime_tokio_compat_inverted` (`benches/bench_runtime_compat.rs:295`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:233`) | 450.16 µs | 3.5400 ms | 0.13 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| w4_mutex_contention | `prime` (`benches/bench_runtime_compat.rs:404`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:392`) | 835.84 µs | 47.651 ms | 0.02 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| w4_mutex_contention | `prime_tokio_compat` (`benches/bench_runtime_compat.rs:416`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:392`) | 51.906 ms | 47.651 ms | 1.09 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| w2_h2_fanin | `prime` (`benches/bench_runtime_compat.rs:749`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:734`) | 161.21 µs | 170.56 µs | 0.95 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| w2_h2_fanin | `prime_tokio_compat` (`benches/bench_runtime_compat.rs:766`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:734`) | 174.58 µs | 170.56 µs | 1.02 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| w3_streaming_response | `prime` (`benches/bench_runtime_compat.rs:808`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:799`) | 66.458 µs | 63.925 µs | 1.04 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| w3_streaming_response | `prime_tokio_compat` (`benches/bench_runtime_compat.rs:819`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:799`) | 62.809 µs | 63.925 µs | 0.98 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| w5_single_stream_get | `prime` (`benches/bench_runtime_compat.rs:855`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:846`) | 30.017 µs | 28.951 µs | 1.04 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| w5_single_stream_get | `prime_tokio_compat` (`benches/bench_runtime_compat.rs:866`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:846`) | 28.338 µs | 28.951 µs | 0.98 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| w5_single_stream_get | `prime_tokio_compat_inverted` (`benches/bench_runtime_compat.rs:881`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:846`) | 29.694 µs | 28.951 µs | 1.03 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| compat_libs_single_stream (h2) | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:647`) | `proxima_default_tokio` (`benches/bench_compat_libraries.rs:633`) | 26.122 µs | 27.435 µs | 0.95 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| compat_libs_single_stream (h2) | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:647`) | `proxima_current_thread` (`benches/bench_compat_libraries.rs:640`) | 26.122 µs | 29.866 µs | 0.87 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| compat_libs_h2_fanin | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:735`) | `proxima_default_tokio` (`benches/bench_compat_libraries.rs:721`) | 160.92 µs | 160.51 µs | 1.00 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| compat_libs_h2_fanin | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:735`) | `proxima_current_thread` (`benches/bench_compat_libraries.rs:728`) | 160.92 µs | 162.58 µs | 0.99 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| compat_libs_multicore_fanin | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:1222`) | `proxima_multi_thread` (`benches/bench_compat_libraries.rs:1208`) | 105.92 µs | 101.73 µs | 1.04 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| compat_libs_multicore_fanin | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:1222`) | `proxima_per_core` (`benches/bench_compat_libraries.rs:1215`) | 105.92 µs | 104.28 µs | 1.02 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |
| compat_libs_multicore_fanin_reuseport | `proxima_reuseport_prime_compat` (`benches/bench_compat_libraries.rs:1608`) | `proxima_reuseport_per_core` (`benches/bench_compat_libraries.rs:1604`) | 96.296 µs | 109.68 µs | 0.88 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 15 |

### Proxima on two runtimes (h2 server)

| workload | proxima arm | incumbent arm | proxima | incumbent | ratio (proxima/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| h2_runtime_swap_proxima_native (single stream, per request) | `per_core_runtime` (`benches/h2_runtime_swap.rs:391`) | `default_tokio` (`benches/h2_runtime_swap.rs:382`) | 28.797 µs | 34.287 µs | 0.84 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| h2_load_5way | `proxima_on_prime` (`benches/h2_runtime_swap.rs:498`) | `proxima_on_tokio` (`benches/h2_runtime_swap.rs:474`) | 33.226 µs | 29.796 µs | 1.12 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| h2_load_5way | `proxima_on_flume` (`benches/h2_runtime_swap.rs:485`) | `proxima_on_tokio` (`benches/h2_runtime_swap.rs:474`) | 30.465 µs | 29.796 µs | 1.02 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

### Sync and time parity (`proxima::sync`, `proxima::time` vs `tokio::sync`, `tokio::time`)

| workload | proxima arm | incumbent arm | proxima | incumbent | ratio (proxima/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| mutex_parity_w1_io_serializing | `proxima_sync_mutex` (`benches/bench_sync_mutex_parity.rs:61`) | `tokio_sync_mutex` (`benches/bench_sync_mutex_parity.rs:86`) | rerun running | rerun running | rerun running | lower | rerun running | rerun running | rerun running | rerun running |
| mutex_parity_w2_hot_read_admin_write | `proxima_sync_mutex` (`benches/bench_sync_mutex_parity.rs:128`) | `tokio_sync_mutex` (`benches/bench_sync_mutex_parity.rs:168`) | rerun running | rerun running | rerun running | lower | rerun running | rerun running | rerun running | rerun running |
| mutex_parity_w3_async_write_flush | `proxima_sync_mutex` (`benches/bench_sync_mutex_parity.rs:263`) | `tokio_sync_mutex` (`benches/bench_sync_mutex_parity.rs:279`) | rerun running | rerun running | rerun running | lower | rerun running | rerun running | rerun running | rerun running |
| semaphore_bounded_concurrency permits=1 | `proxima_sync_semaphore` (`benches/bench_sync_semaphore_parity.rs:68`) | `tokio_sync_semaphore` (`benches/bench_sync_semaphore_parity.rs:94`) | rerun running | rerun running | rerun running | lower | rerun running | rerun running | rerun running | rerun running |
| semaphore_bounded_concurrency permits=8 | `proxima_sync_semaphore` (`benches/bench_sync_semaphore_parity.rs:68`) | `tokio_sync_semaphore` (`benches/bench_sync_semaphore_parity.rs:94`) | rerun running | rerun running | rerun running | lower | rerun running | rerun running | rerun running | rerun running |
| semaphore_bounded_concurrency permits=64 | `proxima_sync_semaphore` (`benches/bench_sync_semaphore_parity.rs:68`) | `tokio_sync_semaphore` (`benches/bench_sync_semaphore_parity.rs:94`) | rerun running | rerun running | rerun running | lower | rerun running | rerun running | rerun running | rerun running |
| once_cell_parity_w1_cold_init_race | `proxima_sync_once_cell` (`benches/bench_sync_once_cell_parity.rs:68`) | `tokio_sync_once_cell` (`benches/bench_sync_once_cell_parity.rs:99`) | rerun running | rerun running | rerun running | lower | rerun running | rerun running | rerun running | rerun running |
| once_cell_parity_w2_hot_warm_get | `proxima_sync_once_cell` (`benches/bench_sync_once_cell_parity.rs:170`) | `tokio_sync_once_cell` (`benches/bench_sync_once_cell_parity.rs:187`) | rerun running | rerun running | rerun running | lower | rerun running | rerun running | rerun running | rerun running |
| time_parity_w1_timeout_backstop | `proxima_time_timeout` (`benches/bench_time_instant_parity.rs:83`) | `tokio_time_timeout` (`benches/bench_time_instant_parity.rs:112`) | rerun running | rerun running | rerun running | lower | rerun running | rerun running | rerun running | rerun running |
| time_parity_w2_sleep_until_quiesce | `proxima_time_sleep_until_via_sleep` (`benches/bench_time_instant_parity.rs:165`) | `tokio_time_sleep_until` (`benches/bench_time_instant_parity.rs:214`) | rerun running | rerun running | rerun running | lower | rerun running | rerun running | rerun running | rerun running |
| interval_maintenance_50ms_x20 | `proxima_time_interval_stream` (`benches/bench_time_interval_parity.rs:90`) | `tokio_time_interval_skip` (`benches/bench_time_interval_parity.rs:104`) | rerun running | rerun running | rerun running | lower | rerun running | rerun running | rerun running | rerun running |
| interval_maintenance_50ms_x20 | `proxima_time_interval_stream` (`benches/bench_time_interval_parity.rs:90`) | `tokio_time_interval_burst` (`benches/bench_time_interval_parity.rs:121`) | rerun running | rerun running | rerun running | lower | rerun running | rerun running | rerun running | rerun running |
| interval_slow_consumer_50ms_x5 | `proxima_time_interval_stream` (`benches/bench_time_interval_parity.rs:154`) | `tokio_time_interval_skip` (`benches/bench_time_interval_parity.rs:167`) | rerun running | rerun running | rerun running | lower | rerun running | rerun running | rerun running | rerun running |
| interval_slow_consumer_50ms_x5 | `proxima_time_interval_stream` (`benches/bench_time_interval_parity.rs:154`) | `tokio_time_interval_burst` (`benches/bench_time_interval_parity.rs:181`) | rerun running | rerun running | rerun running | lower | rerun running | rerun running | rerun running | rerun running |
| interval_tight_10ms_x100 | `proxima_time_interval_stream` (`benches/bench_time_interval_parity.rs:208`) | `tokio_time_interval` (`benches/bench_time_interval_parity.rs:220`) | rerun running | rerun running | rerun running | lower | rerun running | rerun running | rerun running | rerun running |
| task_join_set_newtype_overhead | `tokio_join_set_via_newtype` (`benches/bench_task_join_set_parity.rs:121`) | `tokio_join_set_raw` (`benches/bench_task_join_set_parity.rs:104`) | 58.554 µs | 58.564 µs | 1.00 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| task_join_set_pipeline_drain | `tokio_join_set_via_newtype` (`benches/bench_task_join_set_parity.rs:168`) | `tokio_join_set_raw` (`benches/bench_task_join_set_parity.rs:153`) | 51.167 ms | 51.182 ms | 1.00 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 20 |
| task_join_set_abort_on_drop | `tokio_join_set_via_newtype` (`benches/bench_task_join_set_parity.rs:303`) | `tokio_join_set_raw` (`benches/bench_task_join_set_parity.rs:299`) | 107.25 ms | 107.20 ms | 1.00 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 10 |

## Run it

Run from the repo root. Features are the `required-features` of each `[[bench]]`. Criterion writes under `${CARGO_TARGET_DIR:-target}/criterion` (the wrapper scripts read that path: `scripts/bench-tokio-compat.sh:22`, `scripts/bench-proxima-runtimes.sh:64`).

Wrapper scripts. Each writes a provenance block (UTC date, machine, load average, commit, rustc) near the top of its results file (`scripts/_bench-common.sh:176-213`, called at `scripts/bench-tokio-compat.sh:149` and `scripts/bench-proxima-runtimes.sh:119`). That block fills the date, machine and commit cells. Neither script reads `TRIALS` (grep of both for `TRIALS` has no hit), so for these two the runs cell is the number of times the script was invoked, recorded by whoever reruns.

```sh
scripts/bench-tokio-compat.sh
scripts/bench-proxima-runtimes.sh
```

- `scripts/bench-tokio-compat.sh`: runs `bench_runtime_compat` and `bench_compat_libraries` (`:33-38`) with features `http2,tcp,http1,runtime-tokio,runtime-prime-full,prime-tokio-compat,prime-tokio-compat-inverted,tls,http-hyper,serve-prime` (`:20`); output `RESULTS_bench-tokio-compat_<platform>.md` in `benches` (`:7`, `:21`); needs `jq` (parses criterion `estimates.json`, `scripts/_bench-common.sh:40,60`). Its results file has one table per `bench_compat_libraries` group: `compat_libs_single_stream`, `compat_libs_h2_fanin` and `compat_libs_multicore_fanin` (group reads `scripts/bench-tokio-compat.sh:76-131`, template `:153-186`), plus an HDR table for the `hyper_prime_compat` and `proxima_prime_compat` arms (`:161-166`). So it fills the `compat_libs_*` rows of the "Compat cost" table except `compat_libs_multicore_fanin_reuseport`, which it does not read. The `bench_runtime_compat` rows, including the `_inverted` arms, run under it (`:36-38`) but are not parsed into its results file; read them from the criterion output or from the per-bench log under its `LOGS_DIR` (`scripts/bench-tokio-compat.sh:23,37`).
- `scripts/bench-proxima-runtimes.sh`: runs `h2_runtime_swap` (group `h2_runtime_swap_proxima_native` only), `bench_runtime_compat` (prime arm filter), `bench_spawn_burst`, `bench_runtime_swap` and `h3_runtime_swap`, in order at `:34-54`, with features `runtime-tokio,runtime-prime-full,runtime-prime-executor,runtime-prime-inbox-alloc,runtime-prime-reactor,runtime-prime-bgpool,http1,http2,http-hyper,tcp,tls,prime-tokio-compat` (`:21`); output `RESULTS_bench-proxima-runtimes_<platform>.md` in `benches` (`:24`). The `h3_runtime_swap` step has its own feature list, `H3_FEATURES="http3,runtime-tokio,http3-quinn-compat"` (`:23`, used at `:54`), which equals that bench's `required-features` (`./Cargo.toml:1433`). The script's own results file holds two tables, h2 warm GET and `spawn_burst_1k` (`scripts/bench-proxima-runtimes.sh:128-134`); the `bench_runtime_swap` and `h3_runtime_swap` steps run but are not parsed into it, so read those from the criterion output or the per-bench logs under its `LOGS_DIR` (`:25`).

No wrapper exists for the rest, so each is a plain `cargo bench` line with the `--features` of its `[[bench]]`:

| table rows | command |
|---|---|
| `inbox_*` | `cargo bench --bench bench_inbox --features runtime-prime-inbox-alloc,runtime-tokio` (`./Cargo.toml:1181-1183`) |
| `timer_*` | `cargo bench --bench bench_timer --features runtime-prime-timer,runtime-tokio` (`./Cargo.toml:1212-1214`) |
| `reactor_wake_latency` | `cargo bench --bench bench_reactor --features runtime-prime-reactor,runtime-tokio` (`./Cargo.toml:1217-1219`) |
| `local_exec_*` | `cargo bench --bench bench_local_executor --features runtime-prime-executor,runtime-prime-inbox-alloc,runtime-tokio` (`./Cargo.toml:1222-1224`) |
| `spawn_*` | `cargo bench --bench bench_spawn_burst --features runtime-tokio,runtime-prime-executor,runtime-prime-inbox-alloc,runtime-prime-reactor,runtime-prime-bgpool` (`./Cargo.toml:1246-1248`) |
| `runtime_swap_cross_core_spawn` | same features as spawn burst, `--bench bench_runtime_swap` (`./Cargo.toml:1241-1243`) |
| `h2_runtime_swap_*`, `h2_load_5way` | `cargo bench --bench h2_runtime_swap --features http2,runtime-tokio,runtime-prime-executor,runtime-prime-inbox-alloc,runtime-prime-reactor,runtime-prime-bgpool,http-hyper` (`./Cargo.toml:1388-1391`) |
| Compat cost, `bench_runtime_compat` rows without the wrapper | `cargo bench --bench bench_runtime_compat --features runtime-tokio,runtime-prime-executor,runtime-prime-inbox-alloc,runtime-prime-reactor,runtime-prime-bgpool,http2,tcp,http1,http-hyper,prime-tokio-compat-inverted` (`./Cargo.toml:1261-1263`; the last feature is added so the `_inverted` arms compile, `./Cargo.toml:1104-1107`) |
| Compat cost, `bench_compat_libraries` rows without the wrapper | `cargo bench --bench bench_compat_libraries --features runtime-tokio,runtime-prime-executor,runtime-prime-inbox-alloc,runtime-prime-reactor,runtime-prime-bgpool,prime-tokio-compat,http2,tcp,http1` (`./Cargo.toml:1266-1268`) |
| `serve` | `cargo bench --bench bench_serve_prime_vs_tokio --features runtime-prime-executor,runtime-prime-inbox-alloc,runtime-prime-reactor,runtime-prime-bgpool,http1,tokio` (`./Cargo.toml:2226-2228`) |
| `bg_pool_*` (blocking offload) | `cargo bench --bench bench_background_pool --features runtime-prime-bgpool-rayon,rayon,runtime-tokio` (`./Cargo.toml:1227-1229`) |
| `mutex_parity_*` | `cargo bench --bench bench_sync_mutex_parity --features sync-wrappers` (`./Cargo.toml:2194-2196`) |
| `semaphore_bounded_concurrency` | `cargo bench --bench bench_sync_semaphore_parity --features sync-wrappers` (`./Cargo.toml:2199-2201`) |
| `once_cell_parity_*` | `cargo bench --bench bench_sync_once_cell_parity --features sync-wrappers` (`./Cargo.toml:2204-2206`) |
| `time_parity_*` | `cargo bench --bench bench_time_instant_parity --features sync-wrappers` (`./Cargo.toml:2209-2211`) |
| `interval_*` | `cargo bench --bench bench_time_interval_parity --features sync-wrappers` (`./Cargo.toml:2214-2216`) |
| `task_join_set_*` | `cargo bench --bench bench_task_join_set_parity --features tokio` (`./Cargo.toml:2219-2221`) |

## Gaps

Benches or arms that do not exist yet, and what would close each.

| missing | closes it |
|---|---|
| `timer_register_then_cancel` has a proxima arm only (`benches/bench_timer.rs:190`) | add a `tokio_time` arm that registers and drops sleeps |
| `reactor_turn_n_ready_16` has a proxima arm only (`benches/bench_reactor.rs:169`) | add a tokio arm that readies 16 unix-stream pairs |
| `bench_spawn_burst` and `bench_runtime_swap` have no tokio multi-thread arm; the tokio side is `tokio_per_core` only | add a `tokio_multi_thread` arm to `bench_spawn_burst` and `bench_runtime_swap` |
| no `*_parity` bench for `RwLock`, `Notify`, mpsc, watch, broadcast or oneshot (the parity files in `benches/` cover mutex, semaphore, once_cell, instant, interval and join set) | a parity bench per primitive, same shape as `bench_sync_mutex_parity` |
| the wrapper `scripts/bench-proxima-runtimes.sh` does not build the `_inverted` arms in its `bench_runtime_compat` step (its feature list at `:21` lacks `prime-tokio-compat-inverted`) | add that feature to `FEATURES` at `:21` |
| neither compat wrapper reads `TRIALS`, so there is no 5-run median mode for these rows | add a `TRIALS` mode like `scripts/bench-vs-hyper.sh:35,58-78,81-107` |
| `bench_task_join_set_parity` module doc (`benches/bench_task_join_set_parity.rs:3`) calls the proxima arm a local shim; the arm imports the real type (`benches/bench_task_join_set_parity.rs:64`) | fix the doc, and decide whether the bench should require `runtime-tokio` so the arm is always the newtype |
| `scripts/bench-proxima-runtimes.sh` reads the `tokio_per_core` arm for both its "default tokio multi-thread" and "per-core tokio" spawn-burst rows and prints the default row's CoV in the per-core CoV cell (`:100-103,133-134`) | read a real multi-thread arm for the default row, or drop that row; use the per-core arm's own CoV in the per-core row |

## Where the designs differ

| mechanism | proxima | tokio |
|---|---|---|
| task placement | task pinned to its core for life; `!Send` futures allowed (`proxima-runtime/src/lib.rs:272-274`) | multi-thread flavor moves tasks between workers (`tokio-1.53.3/src/runtime/scheduler/multi_thread/mod.rs:51`) |
| cross-core hand-off | bounded MPSC inbox built from per-producer SPSC lanes (`prime/src/core/inbox.rs:1-4`), full lane is an error | upstream docs, not verified here |
| blocking offload | one shared injector, per-worker queues were tried and rolled back after regressing under single-producer load (`prime/src/os/background.rs:10-11`) | `spawn_blocking` (`tokio-1.53.3/src/task/blocking.rs:220`) |
| tokio APIs on prime | sister tokio runtime per core, extra thread and runtime per core (`prime/src/os/tokio_compat.rs:10-28`) | n/a |
| sync primitives | `proxima::sync` built on futures/async-lock/event-listener, runtime coupling kept on the `Runtime` trait (`proxima-primitives/src/sync/mod.rs:1-9`) | `tokio::sync`, tied to tokio's scheduler |
