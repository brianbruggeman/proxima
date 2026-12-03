# proxima vs flume, crossbeam, std mpsc, tokio mpsc

Counterpart: prime's bounded MPSC inbox built from per-producer SPSC lanes (`prime/src/core/inbox.rs`), `proxima_core::ring::{Ring, StaticRing}` (a Vyukov-style bounded ring, `proxima-core/src/ring/mpsc.rs:8-10`), `proxima::sync::mpsc` (`proxima-primitives/src/sync/mpsc.rs`) and `BoundedQueue` (`proxima-core/src/ring/mod.rs:6`). Incumbents, versions from `Cargo.lock`: flume 0.12.0 (`./Cargo.lock:1787-1788`), crossbeam-queue 0.3.13 (`./Cargo.lock:1260-1261`), crossbeam-deque 0.8.7 (`./Cargo.lock:1241-1242`), crossbeam-utils 0.8.22 (`./Cargo.lock:1269-1270`), tokio 1.53.3 (`./Cargo.lock:6824-6825`). std mpsc has no lock entry: upstream docs, not verified here. Registry copies: `<cargo registry src>/index.crates.io-*/<crate>-<ver>/`.

Status: no fresh run is recorded. Thirteen arm rows exist in the tree today (Measured lists them).

## Answer table

| question | proxima | incumbent |
|---|---|---|
| shape | bounded MPSC: each `Producer` owns one SPSC lane, one `Consumer` round-robins the lanes; cloning past `num_lanes` panics (`prime/src/core/inbox.rs:1-12`) | flume: MPMC, bounded and unbounded (`flume-0.12.0/src/lib.rs:1198`, `:1235`; "multi-producer, multi-consumer" `:3`). crossbeam `ArrayQueue` bounded, `SegQueue` unbounded (`crossbeam-queue-0.3.13/src/array_queue.rs:50`, `crossbeam-queue-0.3.13/src/seg_queue.rs:157`). tokio: `channel(buffer)`, `unbounded_channel()` (`tokio-1.53.3/src/sync/mpsc/bounded.rs:159`, `tokio-1.53.3/src/sync/mpsc/unbounded.rs:95`) |
| producer cost | a single uncontended `Release` store per `try_send` (`prime/src/core/inbox.rs:5-6`) | upstream docs, not verified here |
| backpressure | a full lane is an error to the caller, no waiting: `try_send` returns `SendError::Full` (`prime/src/core/inbox.rs:70-72,564`); `spawn_on_core` returns `InboxFull` (`proxima-runtime/src/lib.rs:287-293`) | flume `bounded` blocks or awaits: upstream docs, not verified here |
| fan-in scaling | per-producer lanes, so no producer-side contention by design (`prime/src/core/inbox.rs:7-8`); the lane count is fixed at construction (`:10-12`) | MPMC queues share a head or tail: upstream design, not verified here |
| async receive | prime's `Consumer` has a non-blocking `try_recv` and an awaitable `recv()` returning `Recv`, a `Future` (`prime/src/core/inbox.rs:723,727,747`); the core shard drains with `try_recv` (`prime/src/os/core_shard.rs:894`). `proxima::sync::mpsc` is the separate async channel, backed by `async-channel`, not by prime lanes or flume (`proxima-primitives/src/sync/mpsc.rs:1-8`) | flume `recv_async`; tokio mpsc is async: upstream docs, not verified here |
| tokio mpsc shape | `proxima::sync::mpsc::channel` / `unbounded_channel` mirror tokio's names (`proxima-primitives/src/sync/mpsc.rs:163`, `:219`); `TrySendError` splits into `Full` / `Closed` (`:13-16`) | the original |
| generic ring | `Ring<T>` (alloc) and `StaticRing<T, N>` (no heap), exported from `proxima-core/src/ring/mod.rs:7,9` | crossbeam `ArrayQueue` |
| no_std | `StaticRing` has no heap (`proxima-core/src/ring/mod.rs:7`); inbox tiers `runtime-prime-inbox-const` (heap-free), `-alloc`, `-dynamic` (`prime/Cargo.toml:86-101`) | the workspace entry pulls crossbeam-queue with `default-features = false, features = ["alloc"]` (`./Cargo.toml:159`); upstream no_std support not verified here |
| dynamic lane pool | `runtime-prime-inbox-dynamic`: a `[floor, ceiling]` lane pool that allocates floor x ring where the fixed inbox allocates num_lanes x ring (`prime/benches/bench_inbox_dynamic.rs:15-17`) | n/a |
| where flume is used inside proxima | `TokioPerCoreRuntime` hands cross-core spawn requests to each core through a per-core `flume::unbounded()` channel (`proxima-runtime/src/tokio/mod.rs:29,39,76`; feature `tokio` pulls `dep:flume`, `proxima-runtime/Cargo.toml:34`) | the incumbent, used as a dependency |

## Where proxima depends on crossbeam

`prime/Cargo.toml:34-35` makes `crossbeam-queue` and `crossbeam-utils` required; `crossbeam-deque` is optional, pulled by the std tier (`prime/Cargo.toml:33,77`).

| use | file:line | what for |
|---|---|---|
| `CachePadded` | `prime/src/core/inbox.rs:67,164-167,195-198` | head, tail and the cached copies of each on separate cache lines in every SPSC lane |
| `SegQueue<usize>` | `prime/src/core/inbox.rs:65,341,366` | `free_lanes`: the pool of unclaimed lanes a cloned `Producer` takes from |
| `SegQueue<u32>` | `prime/src/core/local_executor.rs:39,133` | `remote_ready`: wakes arriving from other threads; single-thread wakes avoid it (`:3-9`) |
| `SegQueue` | `prime/src/os/reactor.rs:30,119` | `cancellations`: source cancellations queued to the reactor |
| `Injector`, `Parker`, `Unparker` | `prime/src/os/background.rs:36-37,65,103-111` | the background pool's shared job queue and worker parking; per-worker queues were tried and rolled back (`:1-4,10-11`) |
| `CachePadded`, `Parker` | `prime/src/os/cohort.rs:86-87` | cohort workers: padding against false sharing, parking at rest |

Outside prime: `proxima-core` takes `crossbeam-queue` under `std` (`proxima-core/Cargo.toml:22-23,83`); `proxima-primitives` uses `ArrayQueue` for replay's per-sink fan-out (`proxima-primitives/src/transport/replay.rs:7`, `:54`, `:142`; the source comment at `:35-38` says the per-sink queue is `ArrayQueue` + `AtomicWaker` and the `Mutex` guards only the multi-field state) and in the `BoundedQueue` parity bench (`proxima-primitives/benches/pipe_bounded_batch_parity.rs:20`).

## Measured

Every number here comes from a fresh run. Every value cell below is `rerun pending` until a fresh run at a known commit fills it. Nothing recorded earlier is repeated here, including the comment-only multipliers in `bench_ring.rs`, `replay.rs` and `docs/runtime-prime-nostd/knob-inventory.md`.

One row per arm that exists today, each incumbent arm opened and confirmed. Ratio is proxima over incumbent.

| arm | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| inbox SPSC, capacity 1024, 20,000 items (`benches/bench_inbox.rs:38-39`): `proxima` (`:131`) vs `flume_unbounded` (`:146`, `flume::unbounded`, `:150`) | rerun pending | rerun pending | rerun pending | lower time | rerun pending | rerun pending | rerun pending | rerun pending |
| inbox SPSC: `proxima` vs `flume_bounded` (`benches/bench_inbox.rs:163`, `flume::bounded`, `:167`) | rerun pending | rerun pending | rerun pending | lower time | rerun pending | rerun pending | rerun pending | rerun pending |
| inbox SPSC: `proxima` vs `std_sync_mpsc` (`benches/bench_inbox.rs:180`, `std::sync::mpsc::sync_channel`, `:184`) | rerun pending | rerun pending | rerun pending | lower time | rerun pending | rerun pending | rerun pending | rerun pending |
| inbox SPSC: `proxima` vs `tokio_mpsc` (`benches/bench_inbox.rs:197`, `tokio::sync::mpsc::channel`, `:201`) | rerun pending | rerun pending | rerun pending | lower time | rerun pending | rerun pending | rerun pending | rerun pending |
| inbox fan-in, 4/8/16/32 producers (`benches/bench_inbox.rs:318-332`): `proxima` (`:232`) vs `flume_bounded` (`:263`); one value per producer count | rerun pending | rerun pending | rerun pending | lower time | rerun pending | rerun pending | rerun pending | rerun pending |
| inbox fan-in, 4/8/16/32 producers: `proxima` vs `tokio_mpsc` (`benches/bench_inbox.rs:289`) | rerun pending | rerun pending | rerun pending | lower time | rerun pending | rerun pending | rerun pending | rerun pending |
| ring, sizes 1,000 and 1,000,000 (`proxima-core/benches/bench_ring.rs:15`): `proxima_ring_single_producer` (`:25`) vs `flume_bounded_single` (`:55`, `flume::bounded`, `:64`) | rerun pending | rerun pending | rerun pending | lower time | rerun pending | rerun pending | rerun pending | rerun pending |
| ring: `proxima_ring_single_producer` vs `crossbeam_array_queue` (`proxima-core/benches/bench_ring.rs:85`, `crossbeam_queue::ArrayQueue`, `:94`) | rerun pending | rerun pending | rerun pending | lower time | rerun pending | rerun pending | rerun pending | rerun pending |
| ring: `proxima_ring_single_producer` vs `tokio_mpsc_bounded` (`proxima-core/benches/bench_ring.rs:115`) | rerun pending | rerun pending | rerun pending | lower time | rerun pending | rerun pending | rerun pending | rerun pending |
| ring drain to register vs crossbeam hoisted: `proxima_drain_to_register` (`proxima-core/benches/bench_ring_decompose.rs:140`) vs `crossbeam_hoisted` (`:167`) | rerun pending | rerun pending | rerun pending | lower time | rerun pending | rerun pending | rerun pending | rerun pending |
| `BoundedQueue` vs inline `ArrayQueue`, passthrough: `generic_passthrough` (`proxima-primitives/benches/pipe_bounded_batch_parity.rs:81`) vs `inline_passthrough` (`:87`); overflow: `generic_overflow` (`:98`) vs `inline_overflow` (`:101`, `force_push`); allocation counts per arm from `report_alloc_parity` (`:51`) | rerun pending | rerun pending | rerun pending | lower time; lower allocations | rerun pending | rerun pending | rerun pending | rerun pending |
| `proxima::sync::mpsc` vs tokio mpsc, bounded 1p1c, capacity 32, 1,024 messages (`benches/bench_sync_compat.rs:53-54`): `proxima_sync_mpsc` (`:160`) vs `tokio` (`:135`, `tokio::sync::mpsc::channel`, `:139`) | rerun pending | rerun pending | rerun pending | lower time | rerun pending | rerun pending | rerun pending | rerun pending |
| `proxima::sync::mpsc` vs tokio mpsc, per-chunk send-to-recv latency histogram: `mpsc_proxima_one_chunk` (`benches/bench_sync_tail.rs:104`, `:132-141`) vs `mpsc_tokio_one_chunk` (`:92`, `:119-128`); custom `main`, `sweep_mpsc_tail` (`:116`) | rerun pending | rerun pending | rerun pending | lower latency | rerun pending | rerun pending | rerun pending | rerun pending |

The inbox fan-in groups are labelled `design-favors: incumbent` in the bench header (`benches/bench_inbox.rs:10-13`), and the SPSC group `design-favors: prime`, "a win here is expected, not the load-bearing claim" (`:120-125`).

Not a proxima-versus-incumbent arm, so not a row:

- `tee_sink_primitives` times three incumbent primitives against each other, `tokio_mpsc` (`benches/tee_sink_primitives.rs:72`), `crossbeam_arrayqueue` (`:81`), `crossbeam_segqueue` (`:90`); it has no proxima arm.
- `bench_inbox_dynamic`'s named incumbent is prime's own `inbox-alloc` (`prime/benches/bench_inbox_dynamic.rs:8-10`).
- `h2_load_5way/proxima_on_flume` and the arm `proxima_on_flume` in `benches/h2_runtime_swap.rs:30-31` compare runtimes, not channels. Flume appears only as the cross-core spawn channel inside `TokioPerCoreRuntime`, created at `proxima-runtime/src/tokio/mod.rs:76`.
- `proxima_static_ring_single_producer` (`proxima-core/benches/bench_ring.rs:191`) compares `StaticRing` with `Ring`, both proxima.

## Run it

From the repo root. Features are each `[[bench]]`'s `required-features`. None were executed for this page. Record `git rev-parse HEAD`, the CPU model and the run count beside each result.

| target | command |
|---|---|
| prime inbox vs flume, std mpsc, tokio mpsc | `cargo bench --bench bench_inbox --features runtime-prime-inbox-alloc,runtime-tokio` (`./Cargo.toml:1181-1183`). Arms `proxima`, `flume_unbounded` (`benches/bench_inbox.rs:146`), `flume_bounded` (`:163`), `std_sync_mpsc` (`:180`), `tokio_mpsc` (`:197`) on SPSC; `proxima`, `flume_bounded`, `tokio_mpsc` on fan-in 4, 8, 16, 32 (`:232,263,289`) |
| proxima ring vs flume, crossbeam, tokio | `cargo bench -p proxima-core --bench bench_ring` (`proxima-core/Cargo.toml:111-113`, no required features); arms `flume_bounded_single`, `crossbeam_array_queue`, `tokio_mpsc_bounded` (`proxima-core/benches/bench_ring.rs:55,85,115`); flume, crossbeam-queue and tokio are dev-deps (`proxima-core/Cargo.toml:94-96`) |
| ring cost decomposition vs crossbeam | `cargo bench -p proxima-core --bench bench_ring_decompose` (`proxima-core/Cargo.toml:115-117`), `crossbeam_hoisted` arm at `bench_ring_decompose.rs:167` |
| `BoundedQueue` vs inline `ArrayQueue` | `cargo bench -p proxima-primitives --bench pipe_bounded_batch_parity` (`proxima-primitives/Cargo.toml:233-235`, no required features; arms described at `pipe_bounded_batch_parity.rs:1-12`) |
| `proxima::sync::mpsc` vs tokio mpsc | `cargo bench --bench bench_sync_compat --features sync-wrappers -- mpsc` (`./Cargo.toml:2168-2171`; the bench's own usage line, `benches/bench_sync_compat.rs:16-17`, uses `-p proxima-lib`, the root package name, `./Cargo.toml:279`) |
| same, latency histogram | `cargo bench --bench bench_sync_tail --features sync-wrappers` (`./Cargo.toml:2173-2176`) |
| dynamic lane pool vs fixed inbox (proxima only) | `cargo bench -p proxima-prime --bench bench_inbox_dynamic --features runtime-prime-inbox-dynamic` (`prime/Cargo.toml:187-190`) |
| tee outbox: tokio mpsc vs crossbeam (incumbents only) | `cargo bench --bench tee_sink_primitives --features tokio` (`./Cargo.toml:1507-1510`) |
| wrapper script | `scripts/bench-proxima.sh` runs `bench_inbox` filtered to the `proxima` arm alone (`scripts/bench-proxima.sh:204-205`, features `runtime-prime-inbox-alloc,runtime-tokio`, filter `proxima`) and writes `benches/RESULTS_bench-proxima_<platform>.md` (`scripts/bench-proxima.sh:8`, `:31`) with a provenance block (`:109`); no script runs the incumbent arms of `bench_inbox`, `bench_ring` or `bench_sync_compat`. The one exception is the incumbents-only `tee_sink_primitives` row above, which the same script runs unfiltered with feature `tokio` (`:224-226`) |

## Gaps

Benches and arms that do not exist yet.

| missing | closes it |
|---|---|
| wrapper script for the incumbent arms of `bench_inbox`, `bench_ring`, `bench_sync_compat` | a script beside `scripts/bench-proxima.sh` that runs the commands in Run it and stamps `provenance_block` (`scripts/_bench-common.sh:202`) |
| flume or crossbeam arm against `proxima::sync::mpsc` | `bench_sync_compat.rs` compares `proxima::sync::mpsc` with tokio only (`:9`); add `flume::bounded` with `recv_async` |
| flume `bounded` and crossbeam against the inbox on fan-in at 8, 16 and 64 producers | `bench_inbox_dynamic` runs 8, 16, 64 producers against prime only (`prime/benches/bench_inbox_dynamic.rs:12-13`); add external arms |
| crossbeam arm in `bench_inbox` | `bench_inbox` has no `ArrayQueue` or `SegQueue` arm; `bench_ring` has `crossbeam_array_queue` but over the ring, not the inbox |
| a channel-only comparison for `TokioPerCoreRuntime`'s flume spawn channel against prime's inbox | `h2_runtime_swap` measures whole h2 servers; add a spawn-dispatch bench over `proxima-runtime/src/tokio/mod.rs:76` and the prime inbox |
| std mpsc and crossbeam-deque facts | no registry copy read for std; crossbeam-deque `Injector` exists at `crossbeam-deque-0.8.7/src/deque.rs:1327` and nothing else was checked |

## Where the designs differ

| mechanism | proxima | incumbents |
|---|---|---|
| fan-in | N producers get N private SPSC lanes, so the consumer polls N lanes (`prime/src/core/inbox.rs:3-8`) | one shared structure; the bench header names this "MPMC contention", the incumbent's design point (`benches/bench_inbox.rs:10-13`) |
| lane lifecycle | fixed lane count at startup, or a `[floor, ceiling]` pool (`prime/src/core/inbox.rs:10-12`, `prime/benches/bench_inbox_dynamic.rs:15-17`) | n/a |
| unclaimed lanes | held in a crossbeam `SegQueue` (`prime/src/core/inbox.rs:341`) | n/a |
| queue-plus-waker fan-out | `ArrayQueue` + `AtomicWaker` per sink, behind a mutex-guarded state, for replay (`proxima-primitives/src/transport/replay.rs:35-38,53-55`) | tokio mpsc, the arm the choice was weighed against (`benches/tee_sink_primitives.rs:11-18`) |
| async channel | `proxima::sync::mpsc` over `async-channel` (`proxima-primitives/src/sync/mpsc.rs:1-8`), chosen because `futures::channel::mpsc` inflates capacity per clone (`:5-7`) | tokio mpsc, flume async |
| background offload | one shared `crossbeam_deque::Injector`, per-worker deques tried and rolled back (`prime/src/os/background.rs:1-4,10-11`) | n/a |
