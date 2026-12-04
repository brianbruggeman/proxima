# proxima vs rayon

Counterpart: the data-parallel layer `prime::os::par` over `ProximaBackgroundPool` (`prime/src/os/par.rs`, `prime/src/os/background.rs`), and the `BackgroundPool` trait in `proxima-runtime` that a rayon pool can also implement. Incumbent: rayon 1.12.0 (`./Cargo.lock:5780-5781`) with rayon-core 1.13.0 (`./Cargo.lock:5790-5791`); registry copies under `<cargo registry src>/index.crates.io-1949cf8c6b5b557f/`, cited below as `rayon-1.12.0/` and `rayon-core-1.13.0/`.

Status: filled from the Linux run at commit 930bb0fcb18 (2026-12-03, i7-9700K 8 cores, Linux 7.3.5-zen1) for latency and multi_producer, and from the rerun of 2026-12-04 on the same machine and commit for the other groups.

## Use it

Four jobs people use rayon for: run an iterator chain in parallel, sort a slice in parallel, run work on a pool you chose, and push work onto a background pool. Each job shows rayon's idiomatic code, then proxima's, then what to know before swapping.

How to read the blocks. Proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation is stripped and `// ...` marks lines left out, nothing else is changed. rayon blocks are the doc-comment examples in the locked registry copies (`rayon-1.12.0`, `rayon-core-1.13.0`; `./Cargo.lock:5780-5781`, `./Cargo.lock:5790-5791`), with the `//!` or `///` markers stripped. No cargo ran for this page, so none of the commands below was run here.

The proxima `par.rs` surface is async: each combinator takes a `&Arc<ProximaBackgroundPool>` and returns a future, so the call ends in `.await`, not in a blocking return. Its tests below are `#[proxima::test]` bodies in `prime/src/os/par.rs` (module `par` of the `prime` library, package `proxima-prime`, `prime/Cargo.toml:2`), gated on `runtime-prime-bgpool-par` (`prime/src/os/par.rs:31`).

### Parallel iterator

rayon: turn `.iter()` into `.par_iter()`; the call blocks and returns the value.

```rust
use rayon::prelude::*;
fn sum_of_squares(input: &[i32]) -> i32 {
    input.par_iter()
         .map(|i| i * i)
         .sum()
}
```

Source: `par_iter` (`rayon-1.12.0/src/iter/mod.rs:14-20`).

proxima: `par_iter(&pool)` returns a builder, `.map` and `.sum` extend it, `.await` runs it on the pool and returns a `Result`.

```rust
async fn par_iter_map_sum_matches_sequential() {
    let pool = build_pool(4);
    const LEN: u32 = 50_000;
    let data: Arc<[u32]> = (0..LEN).collect::<Vec<_>>().into();
    let parallel_sum: u64 = data
        .par_iter(&pool)
        .map(|&item| u64::from(item))
        .sum()
        .await
        .expect("par_iter map sum");
    let expected: u64 = (0..LEN).map(u64::from).sum();
    assert_eq!(parallel_sum, expected);
}
```

Source: `par_iter_map_sum_matches_sequential` (`prime/src/os/par.rs:2013-2026`). Run: `cargo test -p proxima-prime --features runtime-prime-bgpool-par par_iter_map_sum_matches_sequential` (the feature at `prime/Cargo.toml:120`).

The by-hand form under that trait shim is `par_reduce`, which takes an identity, a per-item function and a combine function:

```rust
let sum = par_reduce(
    &pool,
    data,
    || 0u64,
    |&item| u64::from(item),
    |left, right| left.wrapping_add(right),
)
.await
.expect("par_reduce small slice");
```

Source: `par_reduce_sum_small_slice` (`prime/src/os/par.rs:1841-1852`), same command with `par_reduce_sum_small_slice`.

What proxima adds or lacks for this job:

- Adds: every combinator is a `pub async fn` or returns a future, for example `par_sort_by` (`prime/src/os/par.rs:1442`), so a per-core task awaits the result instead of blocking its thread.
- Lacks: the full adaptor chain. `par.rs` lists `filter_map`, `flat_map` and `partition` as not supported (`prime/src/os/par.rs:20-21`), and `rayon::join` is replaced by `futures::join!` (`prime/src/os/par.rs:19`). The builder has `map`, `map_async` and `with_threshold` (`prime/src/os/par.rs:705,710,858`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima_par_iter_map_sum` (`benches/bench_background_pool.rs:1052`) / `rayon_par_iter` (`benches/bench_background_pool.rs:820`) `bg_pool_fork_join` map-sum; incumbent is raw rayon (`ThreadPoolBuilder` with 4 threads, `:819-826`) | a parallel map then sum over the same input on each side, the shape of the job's `par_iter` block. | 1.4874 ms | 1.4959 ms | 0.99 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `arm_name` (`benches/bench_background_pool.rs:1012`; the id is proxima_par_reduce_512, built at runtime) / `rayon_par_iter` (`benches/bench_background_pool.rs:820`) `bg_pool_fork_join`, `par_reduce` at threshold 512 (named from its threshold at line 1011); raw rayon incumbent | `par_reduce` against rayon's reduce, the second proxima block of the job. | 1.5002 ms | 1.4959 ms | 1.00 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `arm_name` (`benches/bench_background_pool.rs:1012`; the id is proxima_par_reduce_2048, built at runtime) / `rayon_par_iter` (`benches/bench_background_pool.rs:820`) `bg_pool_fork_join`, `par_reduce` at threshold 2048; raw rayon incumbent | the same, threshold 2048. | 1.4758 ms | 1.4959 ms | 0.99 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `arm_name` (`benches/bench_background_pool.rs:1012`; the id is proxima_par_reduce_8192, built at runtime) / `rayon_par_iter` (`benches/bench_background_pool.rs:820`) `bg_pool_fork_join`, `par_reduce` at threshold 8192; raw rayon incumbent | the same, threshold 8192. | 1.4877 ms | 1.4959 ms | 0.99 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |

### Parallel sort

rayon: `par_sort_by` sorts in place.

```rust
let mut v = [5, 4, 1, 3, 2];
v.par_sort_by(|a, b| a.cmp(b));
assert_eq!(v, [1, 2, 3, 4, 5]);
```

Source: `par_sort_by` (`rayon-1.12.0/src/slice/mod.rs:445-447`).

proxima: `par_sort_by` takes the `Vec` by value and returns the sorted `Vec`.

```rust
async fn par_sort_by_descending_matches_std() {
    let pool = build_pool(4);
    let data: Vec<u32> = (0..1_000_u32).rev().collect();
    let mut expected = data.clone();
    expected.sort_by(|a, b| b.cmp(a));
    let sorted = par_sort_by(&pool, data, |a, b| b.cmp(a))
        .await
        .expect("par_sort_by descending");
    assert_eq!(sorted, expected);
}
```

Source: `par_sort_by_descending_matches_std` (`prime/src/os/par.rs:2586-2595`). Run: `cargo test -p proxima-prime --features runtime-prime-bgpool-par par_sort_by_descending_matches_std`. The sort is a free function, not a slice method, so `v.par_sort_by(..)` call sites change shape (`prime/src/os/par.rs:1442`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima_par_sort_by` (`benches/bench_background_pool.rs:1281`) / `rayon_par_sort_by` (`benches/bench_background_pool.rs:1304`) `bg_pool_fork_join` sort; raw rayon incumbent | `par_sort_by` on each side over the same input. | 608.50 µs | 58.818 µs | 10.35 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |

### Run work on a chosen pool

rayon: `ThreadPool::install` runs the closure on that pool, so a `par_iter` or `join` inside uses its workers.

```rust
let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
let n = pool.install(|| fib(20));
```

Source: `install` (`rayon-core-1.13.0/src/thread_pool/mod.rs:124-125`).

proxima: `install(pool, work)` is not the same operation. It stores the pool in a thread-local for the duration of the closure and `installed_pool()` reads it back; it does not move the closure onto a pool worker (`prime/src/os/par.rs:1757-1771`). Every `par.rs` combinator still takes its pool as an argument.

```rust
let pool = Arc::new(ProximaBackgroundPool::with_threads(2).expect("build pool"));
let pool_workers = pool.workers();
let seen_workers = install(pool, || {
    installed_pool().map(|installed| installed.workers())
});
assert_eq!(seen_workers, Some(pool_workers));
```

Source: `install_pool_visible_inside_closure` (`prime/src/os/par.rs:2690-2696`). Run: the `par_iter` command above with `install_pool_visible_inside_closure`.

Scoped spawns with an end barrier have the same shape in both: `scope(&pool, |proxima_scope| { proxima_scope.spawn(..) }).await` (`prime/src/os/par.rs:2664-2672`). Multi-spawn scopes that borrow the caller's stack are not supported (`prime/src/os/par.rs:22-23`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `bg_pool_install_chosen_pool/proxima_install` (`benches/bench_background_pool.rs:1452-1465`, timed at `:1479-1481`) / `bg_pool_install_chosen_pool/rayon_install` (`benches/bench_background_pool.rs:1445-1451`, timed at `:1476-1478`); design-favors: incumbent (`benches/bench_background_pool.rs:16`) | `install` of a parallel map-reduce over 100,000 elements (`benches/bench_background_pool.rs:789`) on a named 4-thread pool, same result asserted before timing; proxima uses `install` then `par_reduce` on `installed_pool()`, rayon uses `ThreadPool::install` then `par_iter`. | 1.4851 ms | 1.4849 ms | 1.00 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run; the ranges overlap (proxima 1.4785-1.4932 ms, rayon 1.4786-1.4907 ms), so the run does not separate them |

### Background pool: offload and await the result

rayon: `rayon::spawn` is fire-and-forget on the global pool; there is no handle to await, so a result goes back through a channel you build.

```rust
rayon::spawn(move || {
    GLOBAL_COUNTER.fetch_add(1, Ordering::SeqCst);
});
```

Source: `spawn` (`rayon-core-1.13.0/src/spawn/mod.rs:54-56`).

proxima: `ProximaBackgroundPool::spawn` returns a future for the closure's `Result`; the bench submits 1000 jobs and awaits each handle.

```rust
handles
    .push(pool.spawn(move || Ok::<u32, proxima::ProximaError>(index * 2)));
}
for handle in handles {
    let _ = handle.await;
}
```

Source: `spawn` (`benches/bench_background_pool.rs:109-114`; the first line of the loop is omitted). Run: `cargo bench --bench bench_background_pool --features runtime-prime-bgpool-rayon,rayon,runtime-tokio -- bg_pool_tiny_jobs` (`./Cargo.toml:1233-1235`; `benches/bench_background_pool.rs:18`).

From a `Runtime` handle the fluent form is `blocking(work).spawn()`, which hands the work to the background pool and returns the concrete result type:

```rust
let fut = erased.blocking(|| Ok(7u32)).spawn();
let value = block_on(fut).expect("background work");
```

Source: `fut` (`proxima-runtime/src/ext.rs:515-516`). Run: `cargo test -p proxima-runtime blocking_returns_the_concrete_type_not_an_any_box`.

What the arm named `rayon` in the benches really is. It is not rayon's own API. It is proxima's `RayonBackgroundPool`, a `BackgroundPool` that wraps a `rayon::ThreadPool`. Rayon is the backing pool; the surface under test is proxima's:

```rust
let pool = Arc::new(RayonBackgroundPool::with_threads(4).expect("build pool"));
```

Source: `rayon` (`benches/bench_background_pool.rs:122-123`). Each job goes through `pool.spawn(make_work(index))` (`benches/bench_background_pool.rs:134`), where `make_work` returns a `Box<dyn FnOnce() -> Result<Box<dyn Any + Send>, ProximaError> + Send>` (`benches/bench_background_pool.rs:52-56`); the wrapper adds a `futures::channel::oneshot` pair around rayon's `pool.spawn`:

```rust
let (tx, rx) = oneshot::channel();
self.pool.spawn(move || {
    let result = work();
    let _ = tx.send(result);
});
```

Source: `spawn` (`proxima-runtime/src/background_rayon.rs:68-72`). The bench's raw rayon arms are the fork-join group's `rayon_par_iter`, `rayon_par_iter_filter`, `rayon_par_sort_by`, `rayon_par_chunks_mut` and `rayon_par_bridge`; the `rayon` arm in the other four groups is the boxed wrapper (the Gaps table lists the missing raw arm).

What proxima adds or lacks for this job:

- Adds: awaitable results and a back-end choice. A runtime can store either pool, `ProximaBackgroundPool` or `RayonBackgroundPool`, behind `BackgroundPool` (`proxima-runtime/src/background_rayon.rs:1-14`). Rayon is a `rayon` feature of `proxima-runtime`, so rayon is optional.
- Lacks: rayon's work-stealing. `ProximaBackgroundPool` workers steal only from one shared injector (`prime/src/os/background.rs:1-4`); the design-favors labels in the bench say where that shows (`benches/bench_background_pool.rs:10-16`).
- Lacks: a free `rayon::spawn` on a global pool. Every spawn names a pool or a `Runtime`.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima_typed` (`benches/bench_background_pool.rs:97`) / `rayon` (`benches/bench_background_pool.rs:122`) `bg_pool_tiny_jobs`; the `rayon` arm is `RayonBackgroundPool::with_threads(4)` (`:122`), proxima's own trait impl over rayon, not raw rayon | 1000 tiny jobs (`JOBS_PER_TRIAL`, `:41`) offloaded through the pool and awaited, typed spawn. | 861.33 µs | 667.55 µs | 1.29 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `proxima_dyn` (`benches/bench_background_pool.rs:69`) / `rayon` (`benches/bench_background_pool.rs:122`) `bg_pool_tiny_jobs`, dyn spawn path; same `rayon` arm note | the same 1000 jobs through the boxed dyn path. | 690.26 µs | 667.55 µs | 1.03 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `proxima_typed` (`benches/bench_background_pool.rs:310`) / `rayon` (`benches/bench_background_pool.rs:337`) `bg_pool_cpu_imbalanced`; the `rayon` arm is `RayonBackgroundPool::with_threads(4)` (`:337`), not raw rayon | CPU jobs of uneven size offloaded and awaited. | 7.3505 ms | 7.5419 ms | 0.97 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `proxima_typed` (`benches/bench_background_pool.rs:471`) / `rayon` (`benches/bench_background_pool.rs:493`) `bg_pool_latency`; the `rayon` arm is `RayonBackgroundPool::with_threads(4)` (`:493`), not raw rayon | offload one job and await its result, the latency of a single hand-off. | 888.53 µs | 524.23 µs | 1.69 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `proxima_dyn` (`benches/bench_background_pool.rs:442`) / `rayon` (`benches/bench_background_pool.rs:493`) `bg_pool_latency`, dyn spawn path; same `rayon` arm note | the same single hand-off through the dyn path. | 900.57 µs | 524.23 µs | 1.72 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `proxima_typed` (`benches/bench_background_pool.rs:628`) / `rayon` (`benches/bench_background_pool.rs:663`) `bg_pool_multi_producer`; the `rayon` arm is `RayonBackgroundPool::with_threads(4)` (`:663`), not raw rayon; the bench file marks this group as favoring the incumbent | offload from several producer threads at once and await the results. | 1.3581 ms | 409.96 µs | 3.31 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `proxima_dyn` (`benches/bench_background_pool.rs:587`) / `rayon` (`benches/bench_background_pool.rs:663`) `bg_pool_multi_producer`, dyn spawn path; same notes | the same multi-producer offload through the dyn path. | 661.68 µs | 409.96 µs | 1.61 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |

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
| which features turn this on | umbrella `rayon` = `dep:rayon`, `proxima-runtime/rayon`, `prime?/rayon` (`./Cargo.toml:1014`); `runtime-prime-bgpool-rayon` (`./Cargo.toml:1062`, `prime/Cargo.toml:119`); `runtime-prime-bgpool-par` and `runtime-prime-bgpool-async` (`./Cargo.toml:1067,1072`, `prime/Cargo.toml:120,123`); `par.rs` is gated on `runtime-prime-bgpool-par` (`prime/src/os/par.rs:31`) | n/a |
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
- The `proxima_par_*` arms exist only with `runtime-prime-bgpool-par` (and the `map_async` and `par_stream` arms also with `runtime-prime-bgpool-async`); the bench's `required-features` omit both (`./Cargo.toml:1235`), and `scripts/bench-vs-rayon.sh` enables both (`scripts/bench-vs-rayon.sh:18`).
- `proxima_par_iter_map_collect` builds a `Vec` and `rayon_par_iter` sums, so the pair is the nearest counterpart, not the same output; no rayon `par_iter().collect()` arm exists (see Gaps).
- The tiny-jobs group runs `JOBS_PER_TRIAL = 1000` jobs (`:41`), criterion `sample_size(30)`, 1 s warm-up, 3 s measurement (`:46-48`).

| workload | proxima arm | incumbent arm | proxima | incumbent | ratio (proxima/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| bg_pool_tiny_jobs | `proxima_typed` (`benches/bench_background_pool.rs:97`) | `rayon` (`benches/bench_background_pool.rs:122`) | 861.33 µs | 667.55 µs | 1.29 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_tiny_jobs | `proxima_dyn` (`benches/bench_background_pool.rs:69`) | `rayon` (`benches/bench_background_pool.rs:122`) | 690.26 µs | 667.55 µs | 1.03 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_tiny_jobs (typed API on proxima pool vs on rayon pool) | `proxima_typed` (`benches/bench_background_pool.rs:97`) | `proxima_rayon_backed` (`benches/bench_background_pool.rs:149`) | 861.33 µs | 528.15 µs | 1.63 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_tiny_jobs (dyn API on proxima pool vs on rayon pool) | `proxima_dyn` (`benches/bench_background_pool.rs:69`) | `proxima_rayon_backed_dyn` (`benches/bench_background_pool.rs:178`) | 690.26 µs | 773.54 µs | 0.89 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_cpu_imbalanced | `proxima_typed` (`benches/bench_background_pool.rs:310`) | `rayon` (`benches/bench_background_pool.rs:337`) | 7.3505 ms | 7.5419 ms | 0.97 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_cpu_imbalanced | `proxima_dyn` (`benches/bench_background_pool.rs:276`) | `rayon` (`benches/bench_background_pool.rs:337`) | 7.3297 ms | 7.5419 ms | 0.97 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_cpu_imbalanced (typed API on proxima pool vs on rayon pool) | `proxima_typed` (`benches/bench_background_pool.rs:310`) | `proxima_rayon_backed` (`benches/bench_background_pool.rs:371`) | 7.3505 ms | 7.8070 ms | 0.94 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_latency | `proxima_typed` (`benches/bench_background_pool.rs:471`) | `rayon` (`benches/bench_background_pool.rs:493`) | 888.53 µs | 524.23 µs | 1.69 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_latency | `proxima_dyn` (`benches/bench_background_pool.rs:442`) | `rayon` (`benches/bench_background_pool.rs:493`) | 900.57 µs | 524.23 µs | 1.72 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_latency (typed API on proxima pool vs on rayon pool) | `proxima_typed` (`benches/bench_background_pool.rs:471`) | `proxima_rayon_backed` (`benches/bench_background_pool.rs:522`) | 888.53 µs | 481.95 µs | 1.84 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_multi_producer | `proxima_typed` (`benches/bench_background_pool.rs:628`) | `rayon` (`benches/bench_background_pool.rs:663`) | 1.3581 ms | 409.96 µs | 3.31 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_multi_producer | `proxima_dyn` (`benches/bench_background_pool.rs:587`) | `rayon` (`benches/bench_background_pool.rs:663`) | 661.68 µs | 409.96 µs | 1.61 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_multi_producer (typed API on proxima pool vs on rayon pool) | `proxima_typed` (`benches/bench_background_pool.rs:628`) | `proxima_rayon_backed` (`benches/bench_background_pool.rs:705`) | 1.3581 ms | 339.94 µs | 4.00 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_fork_join (manual 16-chunk typed spawn) | `proxima_typed` (`benches/bench_background_pool.rs:838`) | `rayon_par_iter` (`benches/bench_background_pool.rs:820`) | 1.4887 ms | 1.4959 ms | 1.00 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_fork_join (manual 16-chunk dyn spawn) | `proxima_dyn` (`benches/bench_background_pool.rs:874`) | `rayon_par_iter` (`benches/bench_background_pool.rs:820`) | 1.4902 ms | 1.4959 ms | 1.00 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_fork_join (like-for-like, dyn trait path) | `proxima_dyn` (`benches/bench_background_pool.rs:874`) | `rayon_via_bgpool` (`benches/bench_background_pool.rs:923`) | 1.4902 ms | 1.4937 ms | 1.00 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_fork_join (like-for-like, typed) | `proxima_typed` (`benches/bench_background_pool.rs:838`) | `proxima_rayon_backed` (`benches/bench_background_pool.rs:970`) | 1.4887 ms | 1.4971 ms | 0.99 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_fork_join par_reduce threshold=512 | arm id proxima_par_reduce_512, built at runtime by `arm_name` (`benches/bench_background_pool.rs:1012`) | `rayon_par_iter` (`benches/bench_background_pool.rs:820`) | 1.5002 ms | 1.4959 ms | 1.00 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_fork_join par_reduce threshold=2048 | arm id proxima_par_reduce_2048, built at runtime by `arm_name` (`benches/bench_background_pool.rs:1012`) | `rayon_par_iter` (`benches/bench_background_pool.rs:820`) | 1.4758 ms | 1.4959 ms | 0.99 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_fork_join par_reduce threshold=8192 | arm id proxima_par_reduce_8192, built at runtime by `arm_name` (`benches/bench_background_pool.rs:1012`) | `rayon_par_iter` (`benches/bench_background_pool.rs:820`) | 1.4877 ms | 1.4959 ms | 0.99 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_fork_join par_iter map_sum | `proxima_par_iter_map_sum` (`benches/bench_background_pool.rs:1052`) | `rayon_par_iter` (`benches/bench_background_pool.rs:820`) | 1.4874 ms | 1.4959 ms | 0.99 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_fork_join par_iter map_collect (output is a Vec; rayon arm sums) | `proxima_par_iter_map_collect` (`benches/bench_background_pool.rs:1086`) | `rayon_par_iter` (`benches/bench_background_pool.rs:820`) | 2.1511 ms | 1.4959 ms | 1.44 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_fork_join par_iter map_async_sum | `proxima_par_iter_map_async_sum` (`benches/bench_background_pool.rs:1124`) | `rayon_par_iter` (`benches/bench_background_pool.rs:820`) | 1.5301 ms | 1.4959 ms | 1.02 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_fork_join par_stream then, concurrency=16 | `proxima_par_stream_then_16`, named from its concurrency at `benches/bench_background_pool.rs:1159` | `rayon_par_iter` (`benches/bench_background_pool.rs:820`) | 104.90 ms | 1.4959 ms | 70.13 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_fork_join par_stream then, concurrency=64 | `proxima_par_stream_then_64`, named from its concurrency at `benches/bench_background_pool.rs:1159` | `rayon_par_iter` (`benches/bench_background_pool.rs:820`) | 98.220 ms | 1.4959 ms | 65.66 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_fork_join par_stream then_ordered, concurrency=64 | `proxima_par_stream_then_ordered_64` (`benches/bench_background_pool.rs:1196`) | `rayon_par_iter` (`benches/bench_background_pool.rs:820`) | 100.83 ms | 1.4959 ms | 67.40 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_fork_join par_filter | `proxima_par_filter` (`benches/bench_background_pool.rs:1229`) | `rayon_par_iter_filter` (`benches/bench_background_pool.rs:1257`) | 171.07 µs | 80.486 µs | 2.13 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_fork_join par_sort_by | `proxima_par_sort_by` (`benches/bench_background_pool.rs:1281`) | `rayon_par_sort_by` (`benches/bench_background_pool.rs:1304`) | 608.50 µs | 58.818 µs | 10.35 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_fork_join par_chunks_mut | `proxima_par_chunks_mut` (`benches/bench_background_pool.rs:1325`) | `rayon_par_chunks_mut` (`benches/bench_background_pool.rs:1352`) | 92.241 µs | 11.421 µs | 8.08 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| bg_pool_fork_join par_bridge | `proxima_par_bridge` (`benches/bench_background_pool.rs:1375`) | `rayon_par_bridge` (`benches/bench_background_pool.rs:1403`) | 5.6769 ms | 4.2622 ms | 1.33 | lower | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |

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
| `bg_pool_latency`, `bg_pool_multi_producer` (pool arms only) | `cargo bench --bench bench_background_pool --features runtime-prime-bgpool-rayon,rayon,runtime-tokio -- bg_pool_latency` and the same with `-- bg_pool_multi_producer` (`./Cargo.toml:1233-1235`; group names at `benches/bench_background_pool.rs:431,575`) |
| all groups without the script | `cargo bench --bench bench_background_pool --features runtime-prime-bgpool-rayon,runtime-prime-bgpool-par,runtime-prime-bgpool-async,rayon,runtime-tokio`; the `par.rs` arms are `#[cfg(feature = "runtime-prime-bgpool-par")]` (`benches/bench_background_pool.rs:1009,1049,1083,1226,1278,1322,1373`) and `par.rs` itself is gated on that feature (`prime/src/os/par.rs:31`); the `map_async` and `par_stream` arms also need `runtime-prime-bgpool-async` (`benches/bench_background_pool.rs:1156,1193`; `./Cargo.toml:1072`) |
| one group | append `-- bg_pool_tiny_jobs` (group names at `benches/bench_background_pool.rs:62,260,431,575,806`) |
| `stream_no_block` (inline against offloaded blocking write; not a pair row) | `cargo bench --bench stream_no_block --features runtime-tokio,runtime-prime-bgpool,runtime-prime-bgpool-rayon,rayon` (`./Cargo.toml:1237-1239`; the bench's own comment, `benches/stream_no_block.rs:24`, space-separates them) |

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
| stale comment | `./Cargo.toml:1068-1071` says `runtime-prime-bgpool-async` gives each worker a tokio `current_thread` runtime; `prime/Cargo.toml:121-123` says it drives futures with `futures::executor::block_on` and stays tokio-free. Fix the root comment |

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
