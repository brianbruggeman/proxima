//! micro-bench for the proxima MPSC inbox vs flume / tokio / std baselines.
//!
//! incumbents (versions pinned in Cargo.toml):
//!   - flume 0.12 (bounded + unbounded) — MPMC channel under contention
//!   - tokio::sync::mpsc 1.x — async bounded MPSC for runtime task dispatch
//!   - std::sync::mpsc — std bounded MPSC, single-producer optimized
//!
//! groups (and design-favors per workload):
//!   - inbox_spsc_throughput     design-favors: prime  (per-core SPSC lane is proxima's design)
//!   - inbox_mpsc_fanin_4        design-favors: incumbent (4-producer MPMC contention — flume/tokio design point)
//!   - inbox_mpsc_fanin_8        design-favors: incumbent (8-producer)
//!   - inbox_mpsc_fanin_16       design-favors: incumbent (16-producer, peak contention before oversub)
//!   - inbox_mpsc_fanin_32       design-favors: incumbent (32-producer, 3× oversub on M1)
//!
//! capacity = 1024 across all backends. Throughput::Elements(N) per group so
//! results render as items/sec.
//!
//! requires-features: runtime-prime-inbox-alloc, runtime-tokio (for flume +
//! tokio::sync::mpsc).

#![cfg(all(feature = "runtime-prime-inbox-alloc", feature = "runtime-tokio"))]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::field_reassign_with_default,
    clippy::type_complexity,
    clippy::useless_vec,
    clippy::needless_range_loop,
    clippy::default_constructed_unit_structs
)]

use std::future::Future;
use std::hint::black_box;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};
use std::thread;
use std::time::{Duration, Instant};

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use proxima::pipe::{Exhausted, FanIn, Select, UnpinPipe};
use proxima::runtime::prime::core::inbox;
use proxima_core::markers::DropSafe;

const CAPACITY: usize = 1024;
const ITEMS_PER_TRIAL: usize = 20_000;

fn configure_group<M: criterion::measurement::Measurement>(
    group: &mut criterion::BenchmarkGroup<'_, M>,
) {
    // keep each bench fn under ~30s wall — sample_size * (warm_up + measurement)
    // + per-iter cost. 30 samples × (1s + 2s) = 90s ceiling at worst, typically
    // far less. caller can override per-fn if needed.
    group.sample_size(30);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));
}

fn spsc_round_trip<S, R>(items: usize, send: S, mut recv: R) -> Duration
where
    S: Fn(u64) -> bool + Send + 'static,
    R: FnMut() -> Option<u64>,
{
    let started = Instant::now();
    let producer = thread::spawn(move || {
        for index in 0..items {
            while !send(index as u64) {
                thread::yield_now();
            }
        }
    });
    let mut consumed = 0;
    while consumed < items {
        if recv().is_some() {
            consumed += 1;
        } else {
            thread::yield_now();
        }
    }
    producer.join().unwrap();
    started.elapsed()
}

/// run a many-producer fan-in. `make_senders(n)` returns N independent send
/// closures — each must be Send and own its own backend handle (not share!).
/// for proxima this means a Producer per thread (each owns a lane); for
/// flume/tokio it means a Sender per thread (cheap clone).
fn mpsc_fanin<F, S, R>(
    producers: usize,
    per_producer: usize,
    make_senders: F,
    mut recv: R,
) -> Duration
where
    F: FnOnce(usize) -> Vec<S>,
    S: Fn(u64) -> bool + Send + 'static,
    R: FnMut() -> Option<u64>,
{
    let senders = make_senders(producers);
    assert_eq!(senders.len(), producers);
    let started = Instant::now();
    let mut threads = Vec::with_capacity(producers);
    for send in senders {
        threads.push(thread::spawn(move || {
            for index in 0..per_producer {
                while !send(index as u64) {
                    thread::yield_now();
                }
            }
        }));
    }
    let total = producers * per_producer;
    let mut consumed = 0;
    while consumed < total {
        if recv().is_some() {
            consumed += 1;
        } else {
            thread::yield_now();
        }
    }
    for thread in threads {
        thread.join().unwrap();
    }
    started.elapsed()
}

// design-favors: prime — one producer, one consumer. proxima's per-core SPSC
// lane design is the dominant primitive shape; flume's MPMC machinery
// (cross-thread atomics for multi-producer ordering) is unused here, so flume
// is being measured outside its design point. Std mpsc is purpose-built for
// this case and remains a fair reference. A win here is expected, not the
// load-bearing claim.
fn bench_spsc_throughput(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("inbox_spsc_throughput");
    configure_group(&mut group);
    group.throughput(Throughput::Elements(ITEMS_PER_TRIAL as u64));

    group.bench_function("proxima", |bencher| {
        bencher.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let (producer, consumer) = inbox::channel::<u64>(1, CAPACITY);
                total += spsc_round_trip(
                    ITEMS_PER_TRIAL,
                    move |value| producer.try_send(value).is_ok(),
                    || consumer.try_recv().ok(),
                );
            }
            total
        });
    });

    group.bench_function("flume_unbounded", |bencher| {
        bencher.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let (tx, rx) = flume::unbounded::<u64>();
                let tx_for_send = tx.clone();
                total += spsc_round_trip(
                    ITEMS_PER_TRIAL,
                    move |value| tx_for_send.send(value).is_ok(),
                    || rx.try_recv().ok(),
                );
                drop(tx);
            }
            total
        });
    });

    group.bench_function("flume_bounded", |bencher| {
        bencher.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let (tx, rx) = flume::bounded::<u64>(CAPACITY);
                let tx_for_send = tx.clone();
                total += spsc_round_trip(
                    ITEMS_PER_TRIAL,
                    move |value| tx_for_send.try_send(value).is_ok(),
                    || rx.try_recv().ok(),
                );
                drop(tx);
            }
            total
        });
    });

    group.bench_function("std_sync_mpsc", |bencher| {
        bencher.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let (tx, rx) = std::sync::mpsc::sync_channel::<u64>(CAPACITY);
                let tx_for_send = tx.clone();
                total += spsc_round_trip(
                    ITEMS_PER_TRIAL,
                    move |value| tx_for_send.try_send(value).is_ok(),
                    || rx.try_recv().ok(),
                );
                drop(tx);
            }
            total
        });
    });

    group.bench_function("tokio_mpsc", |bencher| {
        bencher.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let (tx, mut rx) = tokio::sync::mpsc::channel::<u64>(CAPACITY);
                let tx_for_send = tx.clone();
                total += spsc_round_trip(
                    ITEMS_PER_TRIAL,
                    move |value| tx_for_send.try_send(value).is_ok(),
                    || rx.try_recv().ok(),
                );
                drop(tx);
            }
            total
        });
    });

    group.finish();
}

// design-favors: incumbent — N producers contending for a single consumer is
// flume's and tokio mpsc's design point (multi-producer bounded channel with
// cross-thread ordering). A win here is the load-bearing gate-13 claim because
// the incumbent's machinery is fully engaged. (Note: tokio mpsc is async; this
// bench's `try_send` keeps it on the sync fast path, matching proxima's
// shape — async-aware tokio paths are exercised at the runtime layer in
// h2_runtime_swap, not here.)
fn bench_mpsc_fanin(criterion: &mut Criterion, producers: usize) {
    let group_name = format!("inbox_mpsc_fanin_{producers}");
    let mut group = criterion.benchmark_group(&group_name);
    configure_group(&mut group);
    let per_producer = ITEMS_PER_TRIAL / producers;
    let total_items = producers * per_producer;
    group.throughput(Throughput::Elements(total_items as u64));

    group.bench_function("proxima", |bencher| {
        bencher.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let (producer, consumer) = inbox::channel::<u64>(producers, CAPACITY);
                total += mpsc_fanin(
                    producers,
                    per_producer,
                    |n| {
                        let mut handles = Vec::with_capacity(n);
                        let first = producer;
                        for _ in 1..n {
                            handles.push(first.clone());
                        }
                        handles.push(first);
                        handles
                            .into_iter()
                            .map(|handle| {
                                let send: Box<dyn Fn(u64) -> bool + Send> =
                                    Box::new(move |value| handle.try_send(value).is_ok());
                                send
                            })
                            .collect()
                    },
                    || consumer.try_recv().ok(),
                );
            }
            total
        });
    });

    group.bench_function("flume_bounded", |bencher| {
        bencher.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let (tx, rx) = flume::bounded::<u64>(CAPACITY);
                total += mpsc_fanin(
                    producers,
                    per_producer,
                    |n| {
                        (0..n)
                            .map(|_| {
                                let tx = tx.clone();
                                let send: Box<dyn Fn(u64) -> bool + Send> =
                                    Box::new(move |value| tx.try_send(value).is_ok());
                                send
                            })
                            .collect()
                    },
                    || rx.try_recv().ok(),
                );
                drop(tx);
            }
            total
        });
    });

    group.bench_function("tokio_mpsc", |bencher| {
        bencher.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let (tx, mut rx) = tokio::sync::mpsc::channel::<u64>(CAPACITY);
                total += mpsc_fanin(
                    producers,
                    per_producer,
                    |n| {
                        (0..n)
                            .map(|_| {
                                let tx = tx.clone();
                                let send: Box<dyn Fn(u64) -> bool + Send> =
                                    Box::new(move |value| tx.try_send(value).is_ok());
                                send
                            })
                            .collect()
                    },
                    || rx.try_recv().ok(),
                );
                drop(tx);
            }
            total
        });
    });

    group.finish();
}

fn bench_mpsc_fanin_4(criterion: &mut Criterion) {
    bench_mpsc_fanin(criterion, 4);
}

fn bench_mpsc_fanin_8(criterion: &mut Criterion) {
    bench_mpsc_fanin(criterion, 8);
}

fn bench_mpsc_fanin_16(criterion: &mut Criterion) {
    bench_mpsc_fanin(criterion, 16);
}

fn bench_mpsc_fanin_32(criterion: &mut Criterion) {
    bench_mpsc_fanin(criterion, 32);
}

// ---------- wait on several channels at once: proxima FanIn vs flume::Selector ----------

const SELECT_CHANNELS: usize = 4;
const SELECT_PER_CHANNEL: u64 = 1024;

/// source role for `FanIn`: `In = ()`, each call hands out the next ready
/// item from one inbox channel; an empty channel whose producers are gone
/// retires (`Exhausted`), an empty-but-live one pends.
struct InboxSource {
    consumer: inbox::Consumer<u64>,
}

impl DropSafe for InboxSource {}

struct SourceCall(Poll<Result<u64, Exhausted>>);

impl Future for SourceCall {
    type Output = Result<u64, Exhausted>;

    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        self.0
    }
}

impl UnpinPipe for InboxSource {
    type In = ();
    type Out = u64;
    type Err = Exhausted;

    fn call(&self, (): ()) -> impl Future<Output = Result<u64, Exhausted>> + Unpin {
        SourceCall(match self.consumer.try_recv() {
            Ok(value) => Poll::Ready(Ok(value)),
            Err(inbox::TryRecvError::Empty) => Poll::Pending,
            Err(inbox::TryRecvError::Disconnected) => Poll::Ready(Err(Exhausted)),
        })
    }
}

fn select_expected_sum() -> u64 {
    SELECT_CHANNELS as u64 * (0..SELECT_PER_CHANNEL).sum::<u64>()
}

fn proxima_fan_in_drain() -> (u64, u64) {
    let sources: [InboxSource; SELECT_CHANNELS] = core::array::from_fn(|_| {
        let (producer, consumer) = inbox::channel::<u64>(1, CAPACITY);
        for index in 0..SELECT_PER_CHANNEL {
            producer.try_send(index).expect("prefill");
        }
        InboxSource { consumer }
    });
    let fan_in = FanIn::new(sources, Select::RoundRobin);
    let mut context = Context::from_waker(Waker::noop());
    let (mut count, mut sum) = (0u64, 0u64);
    loop {
        let mut call = UnpinPipe::call(&fan_in, ());
        match Pin::new(&mut call).poll(&mut context) {
            Poll::Ready(Ok(value)) => {
                count += 1;
                sum += value;
            }
            Poll::Ready(Err(Exhausted)) => return (count, sum),
            Poll::Pending => {}
        }
    }
}

fn flume_selector_drain() -> (u64, u64) {
    // senders stay alive for the whole drain: a Selector reports a disconnected
    // channel as an immediate `Err` arm even while it still holds queued items,
    // so the drain ends on the message count, not on disconnection.
    let (senders, receivers): (Vec<flume::Sender<u64>>, Vec<flume::Receiver<u64>>) =
        (0..SELECT_CHANNELS)
            .map(|_| {
                let (sender, receiver) = flume::bounded::<u64>(CAPACITY);
                for index in 0..SELECT_PER_CHANNEL {
                    sender.try_send(index).expect("prefill");
                }
                (sender, receiver)
            })
            .unzip();
    let (mut count, mut sum) = (0u64, 0u64);
    // a Selector is consumed by wait(), so one is built per message; that is
    // flume's own design (flume-0.12.0/examples/select.rs:19-23).
    while count < SELECT_PER_CHANNEL * SELECT_CHANNELS as u64 {
        let mut selector = flume::Selector::new();
        for receiver in &receivers {
            selector = selector.recv(receiver, |received| received);
        }
        let value = selector.wait().expect("senders are alive");
        count += 1;
        sum += value;
    }
    drop(senders);
    (count, sum)
}

// design-favors: incumbent for flume (Selector is flume's multi-channel wait);
// proxima's FanIn is a poll-scan over sources, no parking. Not the same scope:
// every channel is pre-filled and ready, so the Selector never parks and the
// FanIn never pends. Neither arm counts allocations; the Selector allocates per
// wait by construction.
fn bench_select_ready_channels(criterion: &mut Criterion) {
    let expected_count = SELECT_PER_CHANNEL * SELECT_CHANNELS as u64;
    assert_eq!(proxima_fan_in_drain(), (expected_count, select_expected_sum()));
    assert_eq!(flume_selector_drain(), (expected_count, select_expected_sum()));

    let mut group = criterion.benchmark_group("select_ready_channels");
    configure_group(&mut group);
    group.throughput(Throughput::Elements(expected_count));
    group.bench_function("proxima_fan_in", |bencher| bencher.iter(proxima_fan_in_drain));
    group.bench_function("flume_selector", |bencher| bencher.iter(flume_selector_drain));
    group.finish();
}

// ---------- try_send into a full channel: Full with the payload intact ----------

const FULL_CAPACITY: usize = 8;
const FULL_PAYLOAD: u64 = 0xDEAD_BEEF;

fn bench_try_send_full(criterion: &mut Criterion) {
    let (producer, _consumer) = inbox::channel::<u64>(1, FULL_CAPACITY);
    for index in 0..FULL_CAPACITY as u64 {
        producer.try_send(index).expect("fill");
    }
    match producer.try_send(FULL_PAYLOAD) {
        Err(inbox::SendError::Full(payload)) => assert_eq!(payload, FULL_PAYLOAD),
        other => panic!("expected Full, got {other:?}"),
    }

    let (sender, _receiver) = flume::bounded::<u64>(FULL_CAPACITY);
    for index in 0..FULL_CAPACITY as u64 {
        sender.try_send(index).expect("fill");
    }
    match sender.try_send(FULL_PAYLOAD) {
        Err(flume::TrySendError::Full(payload)) => assert_eq!(payload, FULL_PAYLOAD),
        other => panic!("expected Full, got {other:?}"),
    }

    let mut group = criterion.benchmark_group("try_send_full");
    configure_group(&mut group);
    group.throughput(Throughput::Elements(1));
    group.bench_function("proxima_inbox", |bencher| {
        bencher.iter(|| match producer.try_send(black_box(FULL_PAYLOAD)) {
            Err(inbox::SendError::Full(payload)) => payload,
            _ => unreachable!("channel is full"),
        });
    });
    group.bench_function("flume_bounded", |bencher| {
        bencher.iter(|| match sender.try_send(black_box(FULL_PAYLOAD)) {
            Err(flume::TrySendError::Full(payload)) => payload,
            _ => unreachable!("channel is full"),
        });
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_spsc_throughput,
    bench_mpsc_fanin_4,
    bench_mpsc_fanin_8,
    bench_mpsc_fanin_16,
    bench_mpsc_fanin_32,
    bench_select_ready_channels,
    bench_try_send_full,
);
criterion_main!(benches);
