# proxima vs flume, crossbeam, std mpsc, tokio mpsc

Counterpart: prime's bounded MPSC inbox built from per-producer SPSC lanes (`prime/src/core/inbox.rs`), `proxima_core::ring::{Ring, StaticRing}` (a Vyukov-style bounded ring, `proxima-core/src/ring/mpsc.rs:8-10`), `proxima::sync::mpsc` (`proxima-primitives/src/sync/mpsc.rs`) and `BoundedQueue` (`proxima-core/src/ring/mod.rs:6`). Incumbents, versions from `Cargo.lock`: flume 0.12.0 (`./Cargo.lock:1787-1788`), crossbeam-queue 0.3.13 (`./Cargo.lock:1260-1261`), crossbeam-deque 0.8.7 (`./Cargo.lock:1241-1242`), crossbeam-utils 0.8.22 (`./Cargo.lock:1269-1270`), tokio 1.53.3 (`./Cargo.lock:6824-6825`). std mpsc has no lock entry: upstream docs, not verified here. Registry copies: `<cargo registry src>/index.crates.io-*/<crate>-<ver>/`.

Status: no fresh run is recorded. Thirteen arm rows exist in the tree today (Measured lists them).

## Use it

Five jobs people use flume or crossbeam for: send from one thread and receive on another, bound a channel and handle a full one, send and receive from async tasks, wait on several channels at once, and keep a fixed-capacity queue. Each job shows the incumbent's idiomatic code, then proxima's, then what to know before swapping.

How to read the blocks. Proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation is stripped and `// ...` marks lines left out, nothing else is changed. flume and crossbeam blocks are the crates' own examples and doc comments in the locked registry copies (`flume-0.12.0`, `./Cargo.lock:1787-1788`; `crossbeam-queue-0.3.13`, `./Cargo.lock:1260-1261`), with the `///` markers stripped. No cargo ran for this page, so none of the commands below was run here; each is the command the file documents, or its `[[example]]` / `[[test]]` `required-features` entry.

Two proxima channels answer this page, and they are different tools. `proxima::sync::mpsc` is the tokio-shaped async channel, backed by `async-channel` (`proxima-primitives/src/sync/mpsc.rs:1-6`). The prime inbox is the lock-free per-producer-lane queue the runtime uses between cores (`prime/src/core/inbox.rs:1-12`). Neither is an MPMC channel like flume: the inbox has one `Consumer`, and `proxima::sync::mpsc` has a single `Receiver`.

### Send on one thread, receive on another

flume: `unbounded()` returns a cloneable `Sender` and a `Receiver`; the receiver iterates until every sender is dropped.

```rust
let (tx, rx) = flume::unbounded();

let t = thread::spawn(move || {
    for msg in rx.iter() {
        println!("Received: {}", msg);
    }
});

tx.send("Hello, world!").unwrap();
tx.send("How are you today?").unwrap();

drop(tx);

t.join().unwrap();
```

Source: `main` (`flume-0.12.0/examples/simple.rs:3-18`).

proxima, threads into the prime inbox: each sending thread claims its own lane, so producers never contend. `channel(num_lanes, lane_capacity)` fixes both up front, and `try_send_mpsc` is the call that claims a lane per thread.

```rust
let (producer, consumer) = channel::<u64>(THREADS + 1, 1024);
let producer = StdArc::new(producer);
let mut handles = Vec::with_capacity(THREADS);
for thread_index in 0..THREADS {
    let producer = producer.clone();
    handles.push(std::thread::spawn(move || {
        for index in 0..PER_THREAD {
            let value = (thread_index as u64) * (PER_THREAD as u64) + index as u64;
            loop {
                match producer.try_send_mpsc(value) {
                    Ok(()) => break,
                    Err(SendError::Full(_)) => std::thread::yield_now(),
                    // ...
                }
            }
        }
    }));
}
```

Source: `try_send_mpsc_routes_each_thread_to_its_own_lane` (`prime/src/core/inbox.rs:982-1008`); the omitted arms are the three `panic!` cases. The receiving side polls, it does not block on an iterator:

```rust
match consumer.try_recv() {
    Ok(value) => received.push(value),
    Err(TryRecvError::Empty) => std::thread::yield_now(),
```

Source: `consumer` (`prime/src/core/inbox.rs:1012-1014`). Run: `cargo test -p proxima-prime --features runtime-prime-inbox-alloc,std try_send_mpsc_routes_each_thread_to_its_own_lane` (the gate on the lane cache is `std` and `runtime-prime-inbox-alloc`, `prime/src/core/inbox.rs:503`).

What proxima adds or lacks for this job:

- Adds: no producer-side contention by design, and a full lane is a value handed back, not a wait (`prime/src/core/inbox.rs:1-8`).
- Lacks: a blocking iterator over the receiver (`rx.iter()`) and sender-count shutdown on the inbox. The test above polls with `try_recv` and `yield_now`. Cloning a `Producer` past `num_lanes` panics (`prime/src/core/inbox.rs:10-12`), so the producer count is a number you pick at construction.
- Lacks: MPMC. One `Consumer` round-robins the lanes (`prime/src/core/inbox.rs:5-6`). A multi-consumer flume channel has no counterpart on this page's proxima side.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima` (`benches/bench_inbox.rs:137`) / `flume_unbounded` (`benches/bench_inbox.rs:152`) `inbox_spsc_throughput` | one producer thread sends 20,000 items (`ITEMS_PER_TRIAL`, `:45`) to one consumer; proxima side is prime's inbox lane (the `try_send` / `Consumer` code in the job), flume side is `flume::unbounded`, capacity 1024 for the proxima lane. | 256.74 µs | 1.4651 ms | 0.18 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `proxima` (`benches/bench_inbox.rs:137`) / `flume_bounded` (`benches/bench_inbox.rs:169`) `inbox_spsc_throughput` | the same send and receive against `flume::bounded` at capacity 1024 (`CAPACITY`, `:44`). | 256.74 µs | 1.6362 ms | 0.16 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `proxima` (`benches/bench_inbox.rs:137`) / `std_sync_mpsc` (`benches/bench_inbox.rs:186`) `inbox_spsc_throughput`; incumbent is `std::sync::mpsc::sync_channel`, not flume | the same send and receive. | 256.74 µs | 387.78 µs | 0.66 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `proxima` (`benches/bench_inbox.rs:137`) / `tokio_mpsc` (`benches/bench_inbox.rs:203`) `inbox_spsc_throughput`; incumbent is `tokio::sync::mpsc::channel`, not flume | the same send and receive. | 256.74 µs | 2.5844 ms | 0.10 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `proxima` (`benches/bench_inbox.rs:238`) / `flume_bounded` (`benches/bench_inbox.rs:269`) `inbox_mpsc_fanin_{4,8,16,32}`, one value per producer count in that order | 4, 8, 16 and 32 producer threads into one consumer, the multi-thread `try_send` case in the job's first proxima block. | 170.24 µs / 596.71 µs / 698.22 µs / 2.0989 ms | 3.5429 ms / 5.7800 ms / 5.1377 ms / 5.1843 ms | 0.05 / 0.10 / 0.14 / 0.40 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `proxima` (`benches/bench_inbox.rs:238`) / `tokio_mpsc` (`benches/bench_inbox.rs:295`) `inbox_mpsc_fanin_{4,8,16,32}`; incumbent is tokio mpsc, not flume | the same four producer counts. | 170.24 µs / 596.71 µs / 698.22 µs / 2.0989 ms | 3.2461 ms / 3.1491 ms / 3.2146 ms / 3.4950 ms | 0.05 / 0.19 / 0.22 / 0.60 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |

### Bounded channel and a full channel

flume: `bounded(cap)`; `send` blocks when full, `try_send` returns an error.

```rust
let (tx, rx) = flume::bounded(32);

for i in 1..33 {
    tx.send(i).unwrap();
}
assert!(tx.try_send(33).is_err());

assert_eq!(rx.try_iter().sum::<u32>(), (1..33).sum());
```

Source: `bounded` (`flume-0.12.0/src/lib.rs:1226-1233`).

proxima, `proxima::sync::mpsc`: `try_send` returns `TrySendError::Full` with the value inside:

```rust
let (sender, _receiver) = channel::<u32>(1);
sender.try_send(1).expect("first slot");
match sender.try_send(2) {
    Err(TrySendError::Full(value)) => assert_eq!(value, 2),
    other => panic!("expected Full, got {other:?}"),
}
```

Source: `bounded_try_send_returns_full_when_at_capacity` (`proxima-primitives/src/sync/mpsc.rs:248-254`). Run: `cargo test -p proxima-primitives bounded_try_send_returns_full_when_at_capacity`.

The prime inbox gives the same answer on its lanes; `SendError::Full` carries the payload back unharmed:

```rust
for index in 0..4 {
    producer.try_send(index).expect("fill");
}
match producer.try_send(99) {
    Err(SendError::Full(payload)) => assert_eq!(payload, 99),
```

Source: `try_send_on_full_returns_payload_unharmed` (`prime/src/core/inbox.rs:833-839`). Run: `cargo test -p proxima-prime --features runtime-prime-inbox-alloc try_send_on_full_returns_payload_unharmed`.

What proxima adds or lacks for this job:

- Adds: on the cross-core path a full inbox is a typed refusal the caller must handle; `spawn_on_core` returns `InboxFull` (`proxima-runtime/src/lib.rs:287-293`).
- Lacks: `send_timeout` and `send_deadline`. The `proxima::sync::mpsc` file lists `send_timeout` as not shimmed and says to compose with `proxima_core::time::timeout` (`proxima-primitives/src/sync/mpsc.rs:29-31`). A capacity of 0 becomes 1 (`proxima-primitives/src/sync/mpsc.rs:164`), so there is no rendezvous channel.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima` (`benches/bench_inbox.rs:137`) / `flume_bounded` (`benches/bench_inbox.rs:169`) `inbox_spsc_throughput`; part of the job: the bounded queue's send and receive | 20,000 items through a capacity-1024 bounded queue on each side (prime's inbox lane against `flume::bounded`). The `Full` return itself is not timed on its own. | 256.74 µs | 1.6362 ms | 0.16 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| `proxima_sync_mpsc` (`benches/bench_sync_compat.rs:160`) / `tokio` (`benches/bench_sync_compat.rs:135`) `proxima::sync::mpsc` bounded 1p1c; incumbent is tokio mpsc, not flume | 1,024 messages at capacity 32 (`benches/bench_sync_compat.rs:53-54`) through `proxima::sync::mpsc`, the type the second block shows. | 260.64 µs | 296.53 µs | 0.88 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

### Async send and receive

flume: `send_async` and `recv_async` on the same channel, here driven by async-std.

```rust
let (tx, rx) = flume::bounded(1);

let t = async_std::task::spawn(async move {
    while let Ok(msg) = rx.recv_async().await {
        println!("Received: {}", msg);
    }
});

tx.send_async("Hello, world!").await.unwrap();
tx.send_async("How are you today?").await.unwrap();

drop(tx);

t.await;
```

Source: `main` (`flume-0.12.0/examples/async.rs:3-18`).

proxima: `send` and `recv` are the async calls on `proxima::sync::mpsc`; `recv` resolves to `None` once every sender is dropped.

```rust
let (sender, mut receiver) = channel::<u32>(4);
block_on(async move {
    sender.send(7).await.expect("send");
    assert_eq!(receiver.recv().await, Some(7));
});
```

Source: `bounded_send_recv_roundtrips` (`proxima-primitives/src/sync/mpsc.rs:239-245`). Run: `cargo test -p proxima-primitives send_recv_roundtrips`. `recv_blocking` is the synchronous receive for a thread outside an executor:

```rust
let (sender, receiver) = channel::<u32>(1);
sender.try_send(31).expect("value should be accepted");
assert!(sender.close());
assert_eq!(receiver.recv_blocking(), Some(31));
assert_eq!(receiver.recv_blocking(), None);
```

Source: `mpsc_receiver_blocking_drains_after_sender_close` (`proxima-primitives/src/sync/mpsc.rs:293-299`). Run: `cargo test -p proxima-primitives mpsc_receiver_blocking_drains_after_sender_close`.

What proxima adds or lacks for this job:

- Adds: `Sender::close` (`proxima-primitives/src/sync/mpsc.rs:133`) hands back a send that was waiting for capacity and lets the receiver drain what was accepted (`mpsc_sender_close_returns_pending_send_and_drains_accepted_values`, `proxima-primitives/src/sync/mpsc.rs:270-290`). flume closes only when every handle is dropped.
- Lacks: one handle type for sync and async. flume's `Sender` has `send` and `send_async`; here the async `send` takes `&self`, and a thread outside an executor uses `recv_blocking` on the receiver (`proxima-primitives/src/sync/mpsc.rs:153`) and `futures::executor::block_on` for sends. The tokio comparison for the same file is on proxima-vs-tokio.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima_sync_mpsc` (`benches/bench_sync_compat.rs:160`) / `tokio` (`benches/bench_sync_compat.rs:135`) `proxima::sync::mpsc` bounded 1p1c; incumbent is tokio mpsc, not flume | async send and receive of 1,024 messages at capacity 32 (`benches/bench_sync_compat.rs:53-54`). | 260.64 µs | 296.53 µs | 0.88 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `mpsc_proxima_one_chunk` (`benches/bench_sync_tail.rs:104`) / `mpsc_tokio_one_chunk` (`benches/bench_sync_tail.rs:92`) per-chunk send-to-recv latency histogram; incumbent is tokio mpsc, not flume | the latency of one chunk from async send to async recv, tail rather than mean. | mean 82 ns (p99 87 ns) | mean 90 ns (p99 624 ns) | 0.91 on mean (0.14 on p99) | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | count=16175072 / 13565457 (3 s per arm) |

### Wait on several channels at once

flume: `Selector` races two receivers and runs the handler of whichever has a message.

```rust
let winner = Selector::new()
    .recv(&red_rx, |msg| msg)
    .recv(&blue_rx, |msg| msg)
    .wait()
    .unwrap();
```

Source: `winner` (`flume-0.12.0/examples/select.rs:19-23`; it needs flume's `select` feature, `flume-0.12.0/examples/select.rs:1`).

proxima: the equivalent is not a channel feature, it is the fan-in pipe. `FanIn` merges `N` source pipes into one, pull-based and round-robin fair; a source with nothing ready is skipped for that pass, not treated as drained (`examples/fan_in/main.rs:1-6`). `Select` picks which ready source goes next: `RoundRobin` (`proxima-primitives/src/pipe/fan_in.rs:112`), `Fifo` (`:115`) or `Lifo` (`:117`), and `FanInStrategy` is the open trait for your own (`proxima-primitives/src/pipe/fan_in.rs:97-103`).

```rust
let orders = Upstream::new("orders", [false, true, true], Counter::new(1, 1));
let payments = Upstream::new("payments", [false, true, true], Counter::new(10, 10));
let shipping = Upstream::new("shipping", [false, true], Counter::new(100, 100));

let drained = drain_merged(FanIn::new([orders, payments, shipping], Select::RoundRobin));
```

Source: `orders` (`examples/fan_in/main.rs:30-34`). Run: `cargo run --example fan_in` (`examples/fan_in/main.rs:12`; the `[[example]]` entry has no `required-features`, `./Cargo.toml:1624-1626`). The example drives the merge by polling `Pipe::call(&fan_in, ())` until it returns `Exhausted`, using a no-op `waker` (`examples/fan_in/main.rs:82-97`). `Upstream` and `Counter` are private fixtures in that file, so the example is the shape to copy, not a type to import; `FanIn`, `Select`, `Exhausted` and `FanInStrategy` are the `proxima_primitives::pipe` items it imports (`examples/fan_in/main.rs:25`).

What proxima adds or lacks for this job:

- Adds: the merge is a pipe (source form, `In = ()`), so it composes with the rest of the algebra instead of being a one-off `select` call (`examples/fan_in/main.rs:34`).
- Lacks: a channel-level blocking `select` that waits on `Receiver`s. The sources are pipes, not `proxima::sync::mpsc::Receiver`s. `grep -rln 'FanIn::new' examples tests proxima-primitives/src` lists the `fan_in` and `gate` examples and four files under `proxima-primitives/src/pipe/`, and `grep -c mpsc` over each of those six files is 0, so no example wires a channel receiver as a source.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `select_ready_channels/proxima_fan_in` (`benches/bench_inbox.rs:382-404`, timed at `:449`) / `select_ready_channels/flume_selector` (`benches/bench_inbox.rs:406-431`, timed at `:450`); design-favors: incumbent (`benches/bench_inbox.rs:434-437`) | drain 4 pre-filled channels of 1,024 messages each, 4,096 messages total (`benches/bench_inbox.rs:342-343`), every channel always ready so nothing parks; proxima polls `FanIn` with `Select::RoundRobin`, flume builds one `Selector` per message and calls `wait()`. Channel capacity 1,024 (`benches/bench_inbox.rs:44`). | 47.383 µs | 554.27 µs | 0.0855 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 75a16b1baea | 1 criterion run |

### A fixed-capacity queue

crossbeam: `ArrayQueue::new(cap)`; `push` hands the value back when full.

```rust
let q = ArrayQueue::new(2);

assert_eq!(q.push('a'), Ok(()));
assert_eq!(q.push('b'), Ok(()));
assert_eq!(q.push('c'), Err('c'));
assert_eq!(q.pop(), Some('a'));
```

Source: `q` (`crossbeam-queue-0.3.13/src/array_queue.rs:43-48`).

proxima: `Ring` is the bounded Vyukov ring (`proxima-core/src/ring/mpsc.rs:8-10`). `push` returns `Err(value)` when full and `dequeue` pops one record; both are safe from any number of threads (`proxima-core/src/ring/mpsc.rs:214-232`). A `Drainer` batch-drains into a caller buffer:

```rust
let ring = Ring::new(4).unwrap();
assert_eq!(ring.cap(), 4);

for value in 0..4u32 {
    ring.push(value).unwrap();
}
assert_eq!(ring.push(99), Err(99));

let mut out = [0u32; 4];
let mut drainer = Drainer::new(&ring);
assert_eq!(drainer.drain_into(&mut out), 4);
assert_eq!(out, [0, 1, 2, 3]);
```

Source: `worked_example_fifo_full_at_cap_then_reclaim` (`proxima-core/src/ring/mpsc.rs:516-528`). Run: `cargo test -p proxima-core --features alloc worked_example_fifo_full_at_cap_then_reclaim` (`Ring` and `Drainer` are `alloc`-gated, `proxima-core/src/ring/mod.rs:8-9`; `StaticRing` is the heap-free variant, `proxima-core/src/ring/mod.rs:7`).

What proxima adds or lacks for this job:

- Adds: a `StaticRing<T, N>` with no heap, and a capacity error type for a zero-sized ring (`proxima-core/src/ring/mod.rs:11-14`). The capacity rounds up to a power of two with a minimum of two (`proxima-core/src/ring/mpsc.rs:557`).
- Lacks: a ring-buffer mode that overwrites. `grep -c force_push proxima-core/src/ring/mpsc.rs` is 0, so a full `Ring` always refuses the push.
- Lacks: an unbounded queue. crossbeam `SegQueue` has no `Ring` counterpart; unbounded is `proxima::sync::mpsc::unbounded_channel` (`proxima-primitives/src/sync/mpsc.rs:219`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima_ring_single_producer` (`proxima-core/benches/bench_ring.rs:25`) / `crossbeam_array_queue` (`proxima-core/benches/bench_ring.rs:85`) `c1_ring`, sizes 1,000 and 1,000,000 in that order | single-producer push and pop of that many items through `proxima_core::ring::Ring` against `crossbeam_queue::ArrayQueue` (`:94`). | 15.838 µs / 16.551 ms | 16.640 µs / 17.352 ms | 0.95 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `proxima_drain_to_register` (`proxima-core/benches/bench_ring_decompose.rs:140`) / `crossbeam_hoisted` (`proxima-core/benches/bench_ring_decompose.rs:167`) `ring_decompose`, sizes 4096, 16384, 65536, 262144, 1048576 in that order | the ring's push-and-drain with the consumer's drain into a register, against crossbeam with the hoisted loop; the decomposition of the row above. | 64.612 µs / 259.30 µs / 1.0396 ms / 4.1602 ms / 16.903 ms | 68.920 µs / 276.60 µs / 1.1129 ms / 4.4469 ms / 18.095 ms | 0.94 / 0.94 / 0.93 / 0.94 / 0.93 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `generic_passthrough` (`proxima-primitives/benches/pipe_bounded_batch_parity.rs:81`) / `inline_passthrough` (`proxima-primitives/benches/pipe_bounded_batch_parity.rs:87`) `bounded_parity` passthrough then overflow (`generic_overflow` `:98` against `inline_overflow` `:101`, `force_push`), in that order; incumbent is an inline `ArrayQueue` | `BoundedQueue` against an inline `ArrayQueue` on a passthrough push and an overflow push. Allocations per op are 0 on both sides (`alloc/op: bounded generic=0 inline=0`, the log's `report_alloc_parity` line). | 13.716 ns / 14.171 ns | 14.934 ns / 22.513 ns | 0.92 / 0.63 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `proxima_ring_single_producer` (`proxima-core/benches/bench_ring.rs:25`) / `flume_bounded_single` (`proxima-core/benches/bench_ring.rs:55`) `c1_ring`, sizes 1,000 and 1,000,000; incumbent is `flume::bounded` (`:64`), not the page's `ArrayQueue` | the same single-producer push and pop. | 15.838 µs / 16.551 ms | 19.795 µs / 19.549 ms | 0.80 / 0.85 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `proxima_ring_single_producer` (`proxima-core/benches/bench_ring.rs:25`) / `tokio_mpsc_bounded` (`proxima-core/benches/bench_ring.rs:115`) `c1_ring`, sizes 1,000 and 1,000,000; incumbent is tokio mpsc, not the page's `ArrayQueue` | the same single-producer push and pop. | 15.838 µs / 16.551 ms | 58.805 µs / 59.627 ms | 0.27 / 0.28 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

## Answer table

| question | proxima | incumbent |
|---|---|---|
| shape | bounded MPSC: each `Producer` owns one SPSC lane, one `Consumer` round-robins the lanes; cloning past `num_lanes` panics (`prime/src/core/inbox.rs:4-12`) | flume: MPMC, bounded and unbounded (`flume-0.12.0/src/lib.rs:1198`, `:1235`; "multi-producer, multi-consumer" `:3`). crossbeam `ArrayQueue` bounded, `SegQueue` unbounded (`crossbeam-queue-0.3.13/src/array_queue.rs:50`, `crossbeam-queue-0.3.13/src/seg_queue.rs:157`). tokio: `channel(buffer)`, `unbounded_channel()` (`tokio-1.53.3/src/sync/mpsc/bounded.rs:159`, `tokio-1.53.3/src/sync/mpsc/unbounded.rs:95`) |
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

Every number here comes from a fresh run. Value cells are filled from the Linux run at commit 930bb0fcb18 (2026-12-03); the bench_sync rows come from the rerun of 2026-12-04 on the same machine and commit. Nothing recorded earlier is repeated here, including the comment-only multipliers in `bench_ring.rs`, `replay.rs` and `docs/runtime-prime-nostd/knob-inventory.md`.

One row per arm that exists today, each incumbent arm opened and confirmed. Ratio is proxima over incumbent.

| arm | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| inbox SPSC, capacity 1024, 20,000 items (`benches/bench_inbox.rs:44-45`): `proxima` (`:137`) vs `flume_unbounded` (`:152`, `flume::unbounded`, `:156`) | 256.74 µs | 1.4651 ms | 0.18 | lower time | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| inbox SPSC: `proxima` vs `flume_bounded` (`benches/bench_inbox.rs:169`, `flume::bounded`, `:173`) | 256.74 µs | 1.6362 ms | 0.16 | lower time | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| inbox SPSC: `proxima` vs `std_sync_mpsc` (`benches/bench_inbox.rs:186`, `std::sync::mpsc::sync_channel`, `:190`) | 256.74 µs | 387.78 µs | 0.66 | lower time | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| inbox SPSC: `proxima` vs `tokio_mpsc` (`benches/bench_inbox.rs:203`, `tokio::sync::mpsc::channel`, `:207`) | 256.74 µs | 2.5844 ms | 0.10 | lower time | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| inbox fan-in, 4/8/16/32 producers (`benches/bench_inbox.rs:318-332`): `proxima` (`:238`) vs `flume_bounded` (`:269`); one value per producer count | 170.24 µs / 596.71 µs / 698.22 µs / 2.0989 ms | 3.5429 ms / 5.7800 ms / 5.1377 ms / 5.1843 ms | 0.05 / 0.10 / 0.14 / 0.40 | lower time | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| inbox fan-in, 4/8/16/32 producers: `proxima` vs `tokio_mpsc` (`benches/bench_inbox.rs:295`) | 170.24 µs / 596.71 µs / 698.22 µs / 2.0989 ms | 3.2461 ms / 3.1491 ms / 3.2146 ms / 3.4950 ms | 0.05 / 0.19 / 0.22 / 0.60 | lower time | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 30 |
| ring, sizes 1,000 and 1,000,000 (`proxima-core/benches/bench_ring.rs:15`): `proxima_ring_single_producer` (`:25`) vs `flume_bounded_single` (`:55`, `flume::bounded`, `:64`) | 15.838 µs / 16.551 ms | 19.795 µs / 19.549 ms | 0.80 / 0.85 | lower time | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| ring: `proxima_ring_single_producer` vs `crossbeam_array_queue` (`proxima-core/benches/bench_ring.rs:85`, `crossbeam_queue::ArrayQueue`, `:94`) | 15.838 µs / 16.551 ms | 16.640 µs / 17.352 ms | 0.95 | lower time | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| ring: `proxima_ring_single_producer` vs `tokio_mpsc_bounded` (`proxima-core/benches/bench_ring.rs:115`) | 15.838 µs / 16.551 ms | 58.805 µs / 59.627 ms | 0.27 / 0.28 | lower time | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| ring drain to register vs crossbeam hoisted: `proxima_drain_to_register` (`proxima-core/benches/bench_ring_decompose.rs:140`) vs `crossbeam_hoisted` (`:167`) | 64.612 µs / 259.30 µs / 1.0396 ms / 4.1602 ms / 16.903 ms | 68.920 µs / 276.60 µs / 1.1129 ms / 4.4469 ms / 18.095 ms | 0.94 / 0.94 / 0.93 / 0.94 / 0.93 | lower time | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `BoundedQueue` vs inline `ArrayQueue`, passthrough: `generic_passthrough` (`proxima-primitives/benches/pipe_bounded_batch_parity.rs:81`) vs `inline_passthrough` (`:87`); overflow: `generic_overflow` (`:98`) vs `inline_overflow` (`:101`, `force_push`); allocation counts per arm from `report_alloc_parity` (`:51`) | 13.716 ns / 14.171 ns | 14.934 ns / 22.513 ns | 0.92 / 0.63 | lower time; lower allocations | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `proxima::sync::mpsc` vs tokio mpsc, bounded 1p1c, capacity 32, 1,024 messages (`benches/bench_sync_compat.rs:53-54`): `proxima_sync_mpsc` (`:160`) vs `tokio` (`:135`, `tokio::sync::mpsc::channel`, `:139`) | 260.64 µs | 296.53 µs | 0.88 | lower time | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `proxima::sync::mpsc` vs tokio mpsc, per-chunk send-to-recv latency histogram: `mpsc_proxima_one_chunk` (`benches/bench_sync_tail.rs:104`, `:132-141`) vs `mpsc_tokio_one_chunk` (`:92`, `:119-128`); custom `main`, `sweep_mpsc_tail` (`:116`) | mean 82 ns (p99 87 ns) | mean 90 ns (p99 624 ns) | 0.91 on mean (0.14 on p99) | lower latency | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | count=16175072 / 13565457 (3 s per arm) |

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
| prime inbox vs flume, std mpsc, tokio mpsc | `cargo bench --bench bench_inbox --features runtime-prime-inbox-alloc,runtime-tokio` (`./Cargo.toml:1182-1185`). Arms `proxima`, `flume_unbounded` (`benches/bench_inbox.rs:152`), `flume_bounded` (`:169`), `std_sync_mpsc` (`:186`), `tokio_mpsc` (`:203`) on SPSC; `proxima`, `flume_bounded`, `tokio_mpsc` on fan-in 4, 8, 16, 32 (`:238,263,289`) |
| proxima ring vs flume, crossbeam, tokio | `cargo bench -p proxima-core --bench bench_ring` (`proxima-core/Cargo.toml:111-113`, no required features); arms `flume_bounded_single`, `crossbeam_array_queue`, `tokio_mpsc_bounded` (`proxima-core/benches/bench_ring.rs:55,85,115`); flume, crossbeam-queue and tokio are dev-deps (`proxima-core/Cargo.toml:94-96`) |
| ring cost decomposition vs crossbeam | `cargo bench -p proxima-core --bench bench_ring_decompose` (`proxima-core/Cargo.toml:115-117`), `crossbeam_hoisted` arm at `bench_ring_decompose.rs:167` |
| `BoundedQueue` vs inline `ArrayQueue` | `cargo bench -p proxima-primitives --bench pipe_bounded_batch_parity` (`proxima-primitives/Cargo.toml:234-236`, no required features; arms described at `pipe_bounded_batch_parity.rs:1-12`) |
| `proxima::sync::mpsc` vs tokio mpsc | `cargo bench --bench bench_sync_compat --features sync-wrappers,tokio -- mpsc` (`./Cargo.toml:2181-2184`; the bench's own usage line, `benches/bench_sync_compat.rs:16-17`, uses `-p proxima-lib`, the root package name, `./Cargo.toml:279`) |
| same, latency histogram | `cargo bench --bench bench_sync_tail --features sync-wrappers,tokio` (`./Cargo.toml:2186-2189`) |
| dynamic lane pool vs fixed inbox (proxima only) | `cargo bench -p proxima-prime --bench bench_inbox_dynamic --features runtime-prime-inbox-dynamic` (`prime/Cargo.toml:187-190`) |
| tee outbox: tokio mpsc vs crossbeam (incumbents only) | `cargo bench --bench tee_sink_primitives --features tokio` (`./Cargo.toml:1520-1523`) |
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
