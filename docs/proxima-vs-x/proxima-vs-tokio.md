# proxima vs tokio

Counterpart: `prime` (per-core async runtime: inbox, reactor, executor, timer, background pool) behind the `proxima_runtime::Runtime` trait, plus the `proxima::sync` / `proxima::time` surface that mirrors `tokio::sync` / `tokio::time`. Incumbent: tokio 1.53.3 (`./Cargo.lock:6824-6825`; registry copy `<cargo registry src>/index.crates.io-1949cf8c6b5b557f/tokio-1.53.3`, cited below as `tokio/`).

Status: the Measured table below is structured and empty. Every value cell reads `rerun pending` until the rerun fills it.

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
| inbox_spsc_throughput | `proxima` (`benches/bench_inbox.rs:131`) | `tokio_mpsc` (`benches/bench_inbox.rs:197`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| inbox_mpsc_fanin_4 | `proxima` (`benches/bench_inbox.rs:232`) | `tokio_mpsc` (`benches/bench_inbox.rs:289`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| inbox_mpsc_fanin_8 | `proxima` (`benches/bench_inbox.rs:232`) | `tokio_mpsc` (`benches/bench_inbox.rs:289`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| inbox_mpsc_fanin_16 | `proxima` (`benches/bench_inbox.rs:232`) | `tokio_mpsc` (`benches/bench_inbox.rs:289`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| inbox_mpsc_fanin_32 | `proxima` (`benches/bench_inbox.rs:232`) | `tokio_mpsc` (`benches/bench_inbox.rs:289`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| timer_register_throughput | `proxima` (`benches/bench_timer.rs:77`) | `tokio_time` (`benches/bench_timer.rs:90`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| timer_drain_throughput | `proxima` (`benches/bench_timer.rs:132`) | `tokio_time_joinall` (`benches/bench_timer.rs:152`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| reactor_wake_latency | `proxima` (`benches/bench_reactor.rs:102`) | `tokio_unix` (`benches/bench_reactor.rs:124`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| local_exec_ready_throughput | `proxima` (`benches/bench_local_executor.rs:60`) | `tokio_localset` (`benches/bench_local_executor.rs:81`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| local_exec_yield_pingpong | `proxima` (`benches/bench_local_executor.rs:140`) | `tokio_localset` (`benches/bench_local_executor.rs:155`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| spawn_burst_1k | `prime` (`benches/bench_spawn_burst.rs:215`) | `tokio_per_core` (`benches/bench_spawn_burst.rs:203`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| spawn_burst_1k | `prime_typed` (`benches/bench_spawn_burst.rs:226`) | `tokio_per_core` (`benches/bench_spawn_burst.rs:203`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| spawn_burst_10k | `prime` (`benches/bench_spawn_burst.rs:215`) | `tokio_per_core` (`benches/bench_spawn_burst.rs:203`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| spawn_burst_10k | `prime_typed` (`benches/bench_spawn_burst.rs:226`) | `tokio_per_core` (`benches/bench_spawn_burst.rs:203`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| spawn_sustained_10k_per_sec | `prime` (`benches/bench_spawn_burst.rs:260`) | `tokio_per_core` (`benches/bench_spawn_burst.rs:247`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| spawn_fanin_1 | `prime` (`benches/bench_spawn_burst.rs:292`) | `tokio_per_core` (`benches/bench_spawn_burst.rs:280`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| spawn_fanin_2 | `prime` (`benches/bench_spawn_burst.rs:292`) | `tokio_per_core` (`benches/bench_spawn_burst.rs:280`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| spawn_fanin_4 | `prime` (`benches/bench_spawn_burst.rs:292`) | `tokio_per_core` (`benches/bench_spawn_burst.rs:280`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| spawn_fanin_8 | `prime` (`benches/bench_spawn_burst.rs:292`) | `tokio_per_core` (`benches/bench_spawn_burst.rs:280`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| runtime_swap_cross_core_spawn | `proxima_runtime` (`benches/bench_runtime_swap.rs:95`) | `tokio_per_core` (`benches/bench_runtime_swap.rs:83`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| serve (h1, `bench_serve_prime_vs_tokio`) | `prime` (`benches/bench_serve_prime_vs_tokio.rs:330`) | `tokio` (`benches/bench_serve_prime_vs_tokio.rs:318`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_tiny_jobs (blocking offload) | `proxima_typed` (`benches/bench_background_pool.rs:96`) | `tokio_spawn_blocking` (`benches/bench_background_pool.rs:202`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_cpu_imbalanced (blocking offload) | `proxima_typed` (`benches/bench_background_pool.rs:309`) | `tokio_spawn_blocking` (`benches/bench_background_pool.rs:397`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_latency (blocking offload) | `proxima_typed` (`benches/bench_background_pool.rs:470`) | `tokio_spawn_blocking` (`benches/bench_background_pool.rs:543`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_multi_producer (blocking offload) | `proxima_typed` (`benches/bench_background_pool.rs:627`) | `tokio_spawn_blocking` (`benches/bench_background_pool.rs:739`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |

### Compat cost (proxima on prime+compat vs proxima on tokio)

| workload | proxima arm | incumbent arm | proxima | incumbent | ratio (proxima/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| w1_per_core_spawn | `prime` (`benches/bench_runtime_compat.rs:245`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:233`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| w1_per_core_spawn | `prime_tokio_compat` (`benches/bench_runtime_compat.rs:257`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:233`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| w1_per_core_spawn | `prime_tokio_compat_batched` (`benches/bench_runtime_compat.rs:276`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:233`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| w1_per_core_spawn | `prime_tokio_compat_inverted` (`benches/bench_runtime_compat.rs:295`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:233`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| w4_mutex_contention | `prime` (`benches/bench_runtime_compat.rs:404`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:392`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| w4_mutex_contention | `prime_tokio_compat` (`benches/bench_runtime_compat.rs:416`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:392`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| w2_h2_fanin | `prime` (`benches/bench_runtime_compat.rs:749`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:734`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| w2_h2_fanin | `prime_tokio_compat` (`benches/bench_runtime_compat.rs:766`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:734`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| w3_streaming_response | `prime` (`benches/bench_runtime_compat.rs:808`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:799`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| w3_streaming_response | `prime_tokio_compat` (`benches/bench_runtime_compat.rs:819`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:799`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| w5_single_stream_get | `prime` (`benches/bench_runtime_compat.rs:855`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:846`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| w5_single_stream_get | `prime_tokio_compat` (`benches/bench_runtime_compat.rs:866`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:846`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| w5_single_stream_get | `prime_tokio_compat_inverted` (`benches/bench_runtime_compat.rs:881`) | `tokio_per_core` (`benches/bench_runtime_compat.rs:846`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_single_stream (h2) | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:647`) | `proxima_default_tokio` (`benches/bench_compat_libraries.rs:633`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_single_stream (h2) | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:647`) | `proxima_current_thread` (`benches/bench_compat_libraries.rs:640`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_h2_fanin | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:735`) | `proxima_default_tokio` (`benches/bench_compat_libraries.rs:721`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_h2_fanin | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:735`) | `proxima_current_thread` (`benches/bench_compat_libraries.rs:728`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_multicore_fanin | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:1222`) | `proxima_multi_thread` (`benches/bench_compat_libraries.rs:1208`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_multicore_fanin | `proxima_prime_compat` (`benches/bench_compat_libraries.rs:1222`) | `proxima_per_core` (`benches/bench_compat_libraries.rs:1215`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| compat_libs_multicore_fanin_reuseport | `proxima_reuseport_prime_compat` (`benches/bench_compat_libraries.rs:1608`) | `proxima_reuseport_per_core` (`benches/bench_compat_libraries.rs:1604`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |

### Proxima on two runtimes (h2 server)

| workload | proxima arm | incumbent arm | proxima | incumbent | ratio (proxima/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| h2_runtime_swap_proxima_native (single stream, per request) | `per_core_runtime` (`benches/h2_runtime_swap.rs:391`) | `default_tokio` (`benches/h2_runtime_swap.rs:382`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_load_5way | `proxima_on_prime` (`benches/h2_runtime_swap.rs:498`) | `proxima_on_tokio` (`benches/h2_runtime_swap.rs:474`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| h2_load_5way | `proxima_on_flume` (`benches/h2_runtime_swap.rs:485`) | `proxima_on_tokio` (`benches/h2_runtime_swap.rs:474`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |

### Sync and time parity (`proxima::sync`, `proxima::time` vs `tokio::sync`, `tokio::time`)

| workload | proxima arm | incumbent arm | proxima | incumbent | ratio (proxima/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| mutex_parity_w1_io_serializing | `proxima_sync_mutex` (`benches/bench_sync_mutex_parity.rs:61`) | `tokio_sync_mutex` (`benches/bench_sync_mutex_parity.rs:86`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| mutex_parity_w2_hot_read_admin_write | `proxima_sync_mutex` (`benches/bench_sync_mutex_parity.rs:128`) | `tokio_sync_mutex` (`benches/bench_sync_mutex_parity.rs:168`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| mutex_parity_w3_async_write_flush | `proxima_sync_mutex` (`benches/bench_sync_mutex_parity.rs:263`) | `tokio_sync_mutex` (`benches/bench_sync_mutex_parity.rs:279`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| semaphore_bounded_concurrency permits=1 | `proxima_sync_semaphore` (`benches/bench_sync_semaphore_parity.rs:68`) | `tokio_sync_semaphore` (`benches/bench_sync_semaphore_parity.rs:94`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| semaphore_bounded_concurrency permits=8 | `proxima_sync_semaphore` (`benches/bench_sync_semaphore_parity.rs:68`) | `tokio_sync_semaphore` (`benches/bench_sync_semaphore_parity.rs:94`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| semaphore_bounded_concurrency permits=64 | `proxima_sync_semaphore` (`benches/bench_sync_semaphore_parity.rs:68`) | `tokio_sync_semaphore` (`benches/bench_sync_semaphore_parity.rs:94`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| once_cell_parity_w1_cold_init_race | `proxima_sync_once_cell` (`benches/bench_sync_once_cell_parity.rs:68`) | `tokio_sync_once_cell` (`benches/bench_sync_once_cell_parity.rs:99`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| once_cell_parity_w2_hot_warm_get | `proxima_sync_once_cell` (`benches/bench_sync_once_cell_parity.rs:170`) | `tokio_sync_once_cell` (`benches/bench_sync_once_cell_parity.rs:187`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| time_parity_w1_timeout_backstop | `proxima_time_timeout` (`benches/bench_time_instant_parity.rs:83`) | `tokio_time_timeout` (`benches/bench_time_instant_parity.rs:112`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| time_parity_w2_sleep_until_quiesce | `proxima_time_sleep_until_via_sleep` (`benches/bench_time_instant_parity.rs:165`) | `tokio_time_sleep_until` (`benches/bench_time_instant_parity.rs:214`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| interval_maintenance_50ms_x20 | `proxima_time_interval_stream` (`benches/bench_time_interval_parity.rs:90`) | `tokio_time_interval_skip` (`benches/bench_time_interval_parity.rs:104`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| interval_maintenance_50ms_x20 | `proxima_time_interval_stream` (`benches/bench_time_interval_parity.rs:90`) | `tokio_time_interval_burst` (`benches/bench_time_interval_parity.rs:121`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| interval_slow_consumer_50ms_x5 | `proxima_time_interval_stream` (`benches/bench_time_interval_parity.rs:154`) | `tokio_time_interval_skip` (`benches/bench_time_interval_parity.rs:167`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| interval_slow_consumer_50ms_x5 | `proxima_time_interval_stream` (`benches/bench_time_interval_parity.rs:154`) | `tokio_time_interval_burst` (`benches/bench_time_interval_parity.rs:181`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| interval_tight_10ms_x100 | `proxima_time_interval_stream` (`benches/bench_time_interval_parity.rs:208`) | `tokio_time_interval` (`benches/bench_time_interval_parity.rs:220`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| task_join_set_newtype_overhead | `tokio_join_set_via_newtype` (`benches/bench_task_join_set_parity.rs:121`) | `tokio_join_set_raw` (`benches/bench_task_join_set_parity.rs:104`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| task_join_set_pipeline_drain | `tokio_join_set_via_newtype` (`benches/bench_task_join_set_parity.rs:168`) | `tokio_join_set_raw` (`benches/bench_task_join_set_parity.rs:153`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| task_join_set_abort_on_drop | `tokio_join_set_via_newtype` (`benches/bench_task_join_set_parity.rs:303`) | `tokio_join_set_raw` (`benches/bench_task_join_set_parity.rs:299`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |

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
