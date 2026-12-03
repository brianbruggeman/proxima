# proxima vs rayon

Counterpart: the data-parallel layer `prime::os::par` over `ProximaBackgroundPool` (`prime/src/os/par.rs`, `prime/src/os/background.rs`), and the `BackgroundPool` trait in `proxima-runtime` that a rayon pool can also implement. Incumbent: rayon 1.12.0 (`./Cargo.lock:5780-5781`) with rayon-core 1.13.0 (`./Cargo.lock:5790-5791`); registry copies under `<cargo registry src>/index.crates.io-1949cf8c6b5b557f/`, cited below as `rayon-1.12.0/` and `rayon-core-1.13.0/`.

Status: the Measured table below is structured and empty. Every value cell reads `rerun pending` until the rerun fills it.

## Answer table

One row per question. "n/a" in the rayon column means the question has no rayon-side answer.

| question | proxima | rayon 1.12.0 |
|---|---|---|
| what is it | `ProximaBackgroundPool`: worker threads steal from one shared `crossbeam_deque::Injector`, park on `Parker` (`prime/src/os/background.rs:1-5`); `par.rs` builds recursive split + `pool.spawn` on top (`prime/src/os/par.rs:3-5`) | "Simple work-stealing parallelism for Rust" (`rayon-1.12.0/Cargo.toml:27`) |
| do workers steal from each other | no: shared injector only; per-worker deques were tried and rolled back after regressing under single-producer load (`prime/src/os/background.rs:10-11`, `prime/src/os/par.rs:17-18`) | yes: each worker owns a deque and steals from the others' (`rayon-core-1.13.0/src/registry.rs:25-26`, `:250-256`, `:873-892`); it also has a shared `Injector` for external jobs (`:131`) |
| is there a parallel iterator chain | no general chain: `ProximaParIter` trait and `ProximaParBuilder` with `.map`, `.map_async`, `.with_threshold` (`prime/src/os/par.rs:668,697,705,710,858`) | `ParallelIterator` with `map`, `filter`, `filter_map`, `flat_map`, `partition`, `collect` and more (`rayon-1.12.0/src/iter/mod.rs:357`, `:593`, `:804`, `:829`, `:855`, `:2054`, `:2125`) |
| which data-parallel shapes exist | `par_reduce`, `par_each`, `par_map_collect` (sync + async), `par_filter`, `par_sort` / `par_sort_by` / `par_sort_unstable`, `par_chunks_mut`, `scope`, `install`, `par_bridge`, all listed in the module doc (`prime/src/os/par.rs:7-14`) | equivalents: `for_each` (`rayon-1.12.0/src/iter/mod.rs:374`), `reduce` (`:983`), `par_sort` (`rayon-1.12.0/src/slice/mod.rs:392`), `par_sort_by` (`:453`), `par_sort_unstable` (`:631`), `par_chunks_mut` (`:288`), `par_bridge` (`rayon-1.12.0/src/iter/par_bridge.rs:55`) |
| is there `join` | no; the module says use `futures::join!` (`prime/src/os/par.rs:19`) | `rayon::join` (`rayon-core-1.13.0/src/join/mod.rs:93`) |
| is there `scope` | `ProximaScope`, `spawn` (`prime/src/os/par.rs:1725,1734`); multi-spawn scope with caller-stack borrows is unsupported (`:22-23`) | `scope` (`rayon-core-1.13.0/src/scope/mod.rs:277`), `Scope::spawn` (`:523`) |
| can work run on a chosen pool | `install(pool, work)`, `installed_pool()` thread-local (`prime/src/os/par.rs:1760,1774`) | `ThreadPool::install` (`rayon-core-1.13.0/src/thread_pool/mod.rs:137`) |
| how is split depth controlled | `chunk_threshold`, default 4 leaves per worker (`prime/src/os/par.rs:4-5`); `default_threshold_for` (`:63`) | upstream docs, not verified here |
| can proxima use rayon's pool | yes: `RayonBackgroundPool` implements `BackgroundPool` over rayon's pool (`proxima-runtime/src/background_rayon.rs:1-14`), feature `rayon` (`proxima-runtime/Cargo.toml:24`) | n/a |
| which features turn this on | umbrella `rayon` = `dep:rayon`, `proxima-runtime/rayon`, `prime?/rayon` (`./Cargo.toml:1012`); `runtime-prime-bgpool-rayon` (`./Cargo.toml:1060`, `prime/Cargo.toml:119`); `runtime-prime-bgpool-par` and `runtime-prime-bgpool-async` (`./Cargo.toml:1065,1070`, `prime/Cargo.toml:120,123`); `par.rs` is gated on `runtime-prime-bgpool-par` (`prime/src/os/par.rs:31`) | n/a |
| does it work without std | no: the pool needs `std` (`prime/Cargo.toml:118`); `proxima-runtime`'s `rayon` feature implies `std` (`proxima-runtime/Cargo.toml:24`) | no `no_std` feature: grep `no_std\|no-std` over `rayon-1.12.0/Cargo.toml`, `rayon-1.12.0/src/lib.rs` and `rayon-core-1.13.0/Cargo.toml` returns no hit |
| is there async fan-out | `ProximaParStreamExt::par_stream`, gated on `runtime-prime-bgpool-async` (`prime/src/os/par.rs:985-987`), then `ProximaParStream::then` (`:1046`) and `then_ordered` (`:1075`); `map_async` (`:858`) | not verified here |
| can blocking work leave a cooperative core | yes: `pool.spawn(write).await` yields the core while the pool runs the write (`benches/stream_no_block.rs:12-17`) | n/a (no async surface read here) |

## Measured

Every cell is filled by the rerun: no cell on this page comes from an earlier run. Each row is one bench arm pair that exists in the tree today, with the `file:line` of both arms; all arms live in `benches/bench_background_pool.rs`. Ratio is proxima over rayon, computed from the two value cells of the same row after the rerun. "better" is the direction that wins for that row. The date, machine, commit and runs cells come from the provenance block that `scripts/bench-vs-rayon.sh` writes (see Run it).

Read this before the table, because the arm called `rayon` is not raw rayon in four of the five groups (a bare line number in these notes is a line of `benches/bench_background_pool.rs`):

- In `bg_pool_tiny_jobs`, `bg_pool_cpu_imbalanced`, `bg_pool_latency` and `bg_pool_multi_producer`, the arm named `rayon` builds `RayonBackgroundPool::with_threads(4)` (`:122`, `:337`, `:493`, `:663`), proxima's own `BackgroundPool` implementation over rayon's pool. In `bg_pool_tiny_jobs` it submits `make_work`, a boxed closure that returns a boxed `dyn Any` (`:51-55,133`). `proxima_rayon_backed` builds the same `RayonBackgroundPool::with_threads(4)` (`:149`) and submits a plain closure returning `u32` (`:161`). `proxima_typed` and `proxima_dyn` build `ProximaBackgroundPool::with_threads(4)` (`:69,97`). So the `rayon` arm pays boxing that `proxima_typed` skips, and the like-for-like pairs are `proxima_typed` against `proxima_rayon_backed` and `proxima_dyn` against `proxima_rayon_backed_dyn`; both kinds of pair have rows below.
- In `bg_pool_fork_join`, the arms named `rayon_par_iter`, `rayon_par_iter_filter`, `rayon_par_sort_by`, `rayon_par_chunks_mut` and `rayon_par_bridge` are raw rayon: each builds `rayon::ThreadPoolBuilder::new().num_threads(4)` (`:819-826`, `:1256-1262`, `:1303-1310`, `:1351-1356`, `:1402-1408`). `rayon_via_bgpool` (`:922`) builds `RayonBackgroundPool` again.
- `proxima_rayon_backed` runs on rayon's own pool, so it measures proxima's wrapper over rayon, not proxima's pool.
- Control, not a rayon pair: `tokio_spawn_blocking` is present in the first four groups (`:202,397,543,739`); its rows are on the tokio page.
- Source-labelled design bias: `bg_pool_tiny_jobs` and `bg_pool_latency` are "design-favors: neither" (`:11,13`); `bg_pool_cpu_imbalanced`, `bg_pool_multi_producer` and `bg_pool_fork_join` are "design-favors: incumbent" (`:12,14,15`).
- The `proxima_par_*` arms exist only with `runtime-prime-bgpool-par` (and the `map_async` and `par_stream` arms also with `runtime-prime-bgpool-async`); the bench's `required-features` omit both (`./Cargo.toml:1229`), and `scripts/bench-vs-rayon.sh` enables both (`scripts/bench-vs-rayon.sh:18`).
- `proxima_par_iter_map_collect` builds a `Vec` and `rayon_par_iter` sums, so the pair is the nearest counterpart, not the same output; no rayon `par_iter().collect()` arm exists (see Gaps).
- The tiny-jobs group runs `JOBS_PER_TRIAL = 1000` jobs (`:41`), criterion `sample_size(30)`, 1 s warm-up, 3 s measurement (`:46-48`).

| workload | proxima arm | incumbent arm | proxima | incumbent | ratio (proxima/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| bg_pool_tiny_jobs | `proxima_typed` (`benches/bench_background_pool.rs:96`) | `rayon` (`benches/bench_background_pool.rs:121`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_tiny_jobs | `proxima_dyn` (`benches/bench_background_pool.rs:68`) | `rayon` (`benches/bench_background_pool.rs:121`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_tiny_jobs (typed API on proxima pool vs on rayon pool) | `proxima_typed` (`benches/bench_background_pool.rs:96`) | `proxima_rayon_backed` (`benches/bench_background_pool.rs:148`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_tiny_jobs (dyn API on proxima pool vs on rayon pool) | `proxima_dyn` (`benches/bench_background_pool.rs:68`) | `proxima_rayon_backed_dyn` (`benches/bench_background_pool.rs:177`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_cpu_imbalanced | `proxima_typed` (`benches/bench_background_pool.rs:309`) | `rayon` (`benches/bench_background_pool.rs:336`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_cpu_imbalanced | `proxima_dyn` (`benches/bench_background_pool.rs:275`) | `rayon` (`benches/bench_background_pool.rs:336`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_cpu_imbalanced (typed API on proxima pool vs on rayon pool) | `proxima_typed` (`benches/bench_background_pool.rs:309`) | `proxima_rayon_backed` (`benches/bench_background_pool.rs:370`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_latency | `proxima_typed` (`benches/bench_background_pool.rs:470`) | `rayon` (`benches/bench_background_pool.rs:492`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_latency | `proxima_dyn` (`benches/bench_background_pool.rs:441`) | `rayon` (`benches/bench_background_pool.rs:492`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_latency (typed API on proxima pool vs on rayon pool) | `proxima_typed` (`benches/bench_background_pool.rs:470`) | `proxima_rayon_backed` (`benches/bench_background_pool.rs:521`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_multi_producer | `proxima_typed` (`benches/bench_background_pool.rs:627`) | `rayon` (`benches/bench_background_pool.rs:662`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_multi_producer | `proxima_dyn` (`benches/bench_background_pool.rs:586`) | `rayon` (`benches/bench_background_pool.rs:662`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_multi_producer (typed API on proxima pool vs on rayon pool) | `proxima_typed` (`benches/bench_background_pool.rs:627`) | `proxima_rayon_backed` (`benches/bench_background_pool.rs:704`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_fork_join (manual 16-chunk typed spawn) | `proxima_typed` (`benches/bench_background_pool.rs:837`) | `rayon_par_iter` (`benches/bench_background_pool.rs:819`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_fork_join (manual 16-chunk dyn spawn) | `proxima_dyn` (`benches/bench_background_pool.rs:873`) | `rayon_par_iter` (`benches/bench_background_pool.rs:819`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_fork_join (like-for-like, dyn trait path) | `proxima_dyn` (`benches/bench_background_pool.rs:873`) | `rayon_via_bgpool` (`benches/bench_background_pool.rs:922`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_fork_join (like-for-like, typed) | `proxima_typed` (`benches/bench_background_pool.rs:837`) | `proxima_rayon_backed` (`benches/bench_background_pool.rs:969`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_fork_join par_reduce threshold=512 | `proxima_par_reduce_512`, named from its threshold at `benches/bench_background_pool.rs:1011` | `rayon_par_iter` (`benches/bench_background_pool.rs:819`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_fork_join par_reduce threshold=2048 | `proxima_par_reduce_2048`, named from its threshold at `benches/bench_background_pool.rs:1011` | `rayon_par_iter` (`benches/bench_background_pool.rs:819`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_fork_join par_reduce threshold=8192 | `proxima_par_reduce_8192`, named from its threshold at `benches/bench_background_pool.rs:1011` | `rayon_par_iter` (`benches/bench_background_pool.rs:819`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_fork_join par_iter map_sum | `proxima_par_iter_map_sum` (`benches/bench_background_pool.rs:1051`) | `rayon_par_iter` (`benches/bench_background_pool.rs:819`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_fork_join par_iter map_collect (output is a Vec; rayon arm sums) | `proxima_par_iter_map_collect` (`benches/bench_background_pool.rs:1085`) | `rayon_par_iter` (`benches/bench_background_pool.rs:819`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_fork_join par_iter map_async_sum | `proxima_par_iter_map_async_sum` (`benches/bench_background_pool.rs:1123`) | `rayon_par_iter` (`benches/bench_background_pool.rs:819`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_fork_join par_stream then, concurrency=16 | `proxima_par_stream_then_16`, named from its concurrency at `benches/bench_background_pool.rs:1158` | `rayon_par_iter` (`benches/bench_background_pool.rs:819`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_fork_join par_stream then, concurrency=64 | `proxima_par_stream_then_64`, named from its concurrency at `benches/bench_background_pool.rs:1158` | `rayon_par_iter` (`benches/bench_background_pool.rs:819`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_fork_join par_stream then_ordered, concurrency=64 | `proxima_par_stream_then_ordered_64` (`benches/bench_background_pool.rs:1195`) | `rayon_par_iter` (`benches/bench_background_pool.rs:819`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_fork_join par_filter | `proxima_par_filter` (`benches/bench_background_pool.rs:1228`) | `rayon_par_iter_filter` (`benches/bench_background_pool.rs:1256`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_fork_join par_sort_by | `proxima_par_sort_by` (`benches/bench_background_pool.rs:1280`) | `rayon_par_sort_by` (`benches/bench_background_pool.rs:1303`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_fork_join par_chunks_mut | `proxima_par_chunks_mut` (`benches/bench_background_pool.rs:1324`) | `rayon_par_chunks_mut` (`benches/bench_background_pool.rs:1351`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| bg_pool_fork_join par_bridge | `proxima_par_bridge` (`benches/bench_background_pool.rs:1374`) | `rayon_par_bridge` (`benches/bench_background_pool.rs:1402`) | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |

`benches/stream_no_block.rs` is not a proxima-against-rayon pair: it reports `victim_iters` (higher is better) and `wall_ms` (lower is better) for inline against offloaded blocking writes (`benches/stream_no_block.rs:19-22`), with no rayon arm. It has no row above and its fresh run is listed under Run it.

## Run it

Run from the repo root. Criterion writes under `${CARGO_TARGET_DIR:-target}/criterion/<group>/<arm>/` (the script reads that path, `scripts/bench-vs-rayon.sh:19`).

```sh
scripts/bench-vs-rayon.sh
```

`scripts/bench-vs-rayon.sh` passes `--no-default-features --features http1,http2,tcp,tls,runtime-tokio,runtime-prime-full,runtime-prime-bgpool-rayon,runtime-prime-bgpool-par,runtime-prime-bgpool-async,rayon` (`:18`), so it enables the `par.rs` and async arms. It runs three groups, `bg_pool_tiny_jobs`, `bg_pool_cpu_imbalanced` and `bg_pool_fork_join` (`:28-30`), and writes `benches/RESULTS_bench-vs-rayon_<platform>.md` (`scripts/bench-vs-rayon.sh:23`) with a provenance block (UTC date, machine, load average, commit, rustc) from `scripts/_bench-common.sh:198-235` (called at `scripts/bench-vs-rayon.sh:118`). That block fills the date, machine and commit cells. The script does not read `TRIALS` (grep for `TRIALS` in it has no hit), so the runs cell is the number of invocations, recorded by whoever reruns. Per-group logs go to the `LOGS_DIR` it sets (`:20`). Its results tables list every arm in `RAYON_ARMS` (`:34-60`), including `proxima_rayon_backed_dyn` and the `par_filter`, `par_sort_by`, `par_chunks_mut` and `par_bridge` pairs (`proxima_par_*` and `rayon_par_*`); an arm a group does not run shows `n/a`, and the header it writes says so (`:116`).

The script does not run `bg_pool_latency` or `bg_pool_multi_producer`, so those rows need the cargo line:

| rows | command |
|---|---|
| `bg_pool_latency`, `bg_pool_multi_producer` (pool arms only) | `cargo bench --bench bench_background_pool --features runtime-prime-bgpool-rayon,rayon,runtime-tokio -- bg_pool_latency` and the same with `-- bg_pool_multi_producer` (`./Cargo.toml:1227-1229`; group names at `benches/bench_background_pool.rs:431,575`) |
| all groups without the script | `cargo bench --bench bench_background_pool --features runtime-prime-bgpool-rayon,runtime-prime-bgpool-par,runtime-prime-bgpool-async,rayon,runtime-tokio`; the `par.rs` arms are `#[cfg(feature = "runtime-prime-bgpool-par")]` (`benches/bench_background_pool.rs:1008,1048,1082,1225,1277,1321,1372`) and `par.rs` itself is gated on that feature (`prime/src/os/par.rs:31`); the `map_async` and `par_stream` arms also need `runtime-prime-bgpool-async` (`benches/bench_background_pool.rs:1155,1192`; `./Cargo.toml:1070`) |
| one group | append `-- bg_pool_tiny_jobs` (group names at `benches/bench_background_pool.rs:62,260,431,575,806`) |
| `stream_no_block` (inline against offloaded blocking write; not a pair row) | `cargo bench --bench stream_no_block --features runtime-tokio,runtime-prime-bgpool,runtime-prime-bgpool-rayon,rayon` (`./Cargo.toml:1231-1233`; the bench's own comment, `benches/stream_no_block.rs:24`, space-separates them) |

## Gaps

Benches or arms that do not exist yet, and what would close each.

| missing | closes it |
|---|---|
| a raw-rayon arm in `bg_pool_tiny_jobs`, `bg_pool_cpu_imbalanced`, `bg_pool_latency`, `bg_pool_multi_producer`: the arm named `rayon` in each builds `RayonBackgroundPool` and boxes through `make_work` | add an arm that submits a plain `u32` closure to a `rayon::ThreadPool` directly |
| a rayon `par_iter().collect()` arm to pair with `proxima_par_iter_map_collect` | add `rayon_par_iter_collect` to `bg_pool_fork_join` |
| a raw-rayon counterpart for `par_stream` and `map_async` (rayon has no async surface read here) | decide whether the async arms are a rayon comparison at all; until then they pair with `rayon_par_iter` as the nearest synchronous shape |
| `scope`, `install` and `join` have no bench arm on either side (`par.rs` has no `join`, `prime/src/os/par.rs:19`) | add `rayon::scope` and `ProximaScope` arms; `join` has no proxima side |
| `bg_pool_latency` and `bg_pool_multi_producer` are not in `scripts/bench-vs-rayon.sh`'s group list (`:27-31`) | add them to `BENCH_GROUPS` |
| allocation or profile evidence for the typed-against-boxed explanation of the tiny-jobs rows | an allocation count per arm for `bg_pool_tiny_jobs` |
| no `TRIALS` mode | add one like `scripts/bench-vs-hyper.sh:35`, `:73` and `:84` |
| stale comment | `./Cargo.toml:1066-1069` says `runtime-prime-bgpool-async` gives each worker a tokio `current_thread` runtime; `prime/Cargo.toml:121-123` says it drives futures with `futures::executor::block_on` and stays tokio-free. Fix the root comment |

## Where the designs differ

| mechanism | proxima | rayon |
|---|---|---|
| work distribution | one shared `Injector`; workers steal from it, never from each other (`prime/src/os/background.rs:1-4`) | per-worker deques plus a shared `Injector` (`rayon-core-1.13.0/src/registry.rs:25-26`, `:131`, `:873-892`) |
| why no deques | v3 per-worker queues regressed under single-producer load and were rolled back (`prime/src/os/background.rs:10-11`) | n/a |
| wakeups | `Parker` per worker, atomic-only notify, no mutex on the producer path (`prime/src/os/background.rs:3-5`) | upstream docs, not verified here |
| result delivery | `futures::channel::oneshot`, awaitable from a per-core task (`prime/src/os/background.rs:5`) | closure returns on the calling thread, upstream docs, not verified here |
| typed vs erased spawn | typed `spawn<F, T>` skips the `Box<dyn FnOnce>` of the object-safe trait path (`prime/src/os/background.rs:12-14,21-24`) | n/a |
| combinators | recursive split + spawn, no adaptor chain; `rayon::join` replaced by `futures::join!` (`prime/src/os/par.rs:3-5,17-20`) | full `ParallelIterator` chain (`rayon-1.12.0/src/iter/mod.rs:357`) |
| rayon inside proxima | `RayonBackgroundPool` plugs rayon in as a `BackgroundPool`, so a runtime can choose either (`proxima-runtime/src/background_rayon.rs:1-14`) | n/a |
