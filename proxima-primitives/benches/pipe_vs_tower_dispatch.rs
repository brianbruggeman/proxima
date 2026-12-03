//! Compare-bench: proxima `Pipe` + `AndThen` / `PipeExt` vs tower 0.5.3
//! `Service` + `ServiceBuilder`, statically dispatched on both sides.
//!
//! Home-turf operation: one request through a stack of stages, all stages doing
//! the same trivial `u64 -> u64` increment, driven by one tokio current-thread
//! runtime (`enable_time`) on both sides. Input and output are `u64` on both
//! sides; every future is a stack value (no `Box`, no `BoxService`, no
//! `DynPipe`), so boxed-vs-boxed is NOT measured here (page gap, still open).
//!
//! Arms:
//!   - `design-favors:ours/proxima_AndThen` - `Increment` pipes chained with
//!     `PipeExt::and_then`, depths x1, x4, x16; `Pipe::call(&self)`.
//!   - `design-favors:incumbent/tower_ServiceBuilder_ready_call` - `N-1`
//!     `map_request` layers over `service_fn(terminal)`, so N increments in
//!     total; driven as the `Service` contract requires,
//!     `svc.ready().await?.call(req).await` (`poll_ready` included).
//!   - `design-favors:incumbent/tower_ServiceBuilder_call_only` - the same
//!     stack with `poll_ready` skipped (every layer here is always ready),
//!     tower's best case, to separate the readiness protocol from the stack.
//!   - `pipe_vs_tower_stack_timeout_map_request`: the realistic layer stack the
//!     page's Gaps name, timeout wrapping map-request wrapping a terminal.
//!     tower: `ServiceBuilder::new().timeout(..).map_request(..).service(..)`
//!     (`design-favors:incumbent`). proxima: a bench-local `Deadline` pipe (the
//!     crate ships no `Timeout` pipe) over `Increment.and_then(Passthrough)`
//!     (`design-favors:ours`).
//!   - `pipe_vs_tower_error_path`: three increments then a stage that fails;
//!     the `Err` crosses every stage on both sides (the rejected request).
//!
//! Differences that cannot be removed:
//!   - tower needs `&mut self` and `poll_ready`; proxima's `call` is `&self`
//!     with no readiness step. The `call_only` arm shows what readiness costs;
//!     it is not a contract-valid way to drive an arbitrary `Service`.
//!   - the proxima timeout is `proxima_core::time::timeout` on the bound
//!     `time-driver-std-thread` driver (the one `H1ClientUpstream` uses); the
//!     tower timeout is `tokio::time::Sleep` on the runtime's wheel. Neither
//!     timer is armed when the inner future is ready on first poll, which is
//!     the case here, so the arm times construction and the first-poll check,
//!     not timer firing.
//!   - tower's `Timeout` converts its error to `BoxError`; proxima's `Deadline`
//!     wraps it in an enum. Neither converts on the success path measured.
//!   - a counting global allocator is installed so allocations over
//!     `ALLOC_PROBE_CALLS` calls are printed before the timing run; it adds one
//!     relaxed atomic add per allocation, which only an allocating arm pays.
//!
//! Allocation budget (stated before measuring): hot path 0 per call on every
//! arm, setup path = building the stack (not measured), error path 0.
//! Run: `cargo bench -p proxima-primitives --bench pipe_vs_tower_dispatch`.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::convert::Infallible;
use std::future::Future;
use std::hint::black_box;
use std::time::{Duration, Instant};

use criterion::measurement::WallTime;
use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main,
};
use proxima_core::time::timeout;
use proxima_primitives::pipe::{Pipe, PipeExt};
use proxima_test::alloc_count::{CountingAllocator, allocations};
use tokio::runtime::{Builder, Runtime};
use tower::{BoxError, Service, ServiceBuilder, ServiceExt, service_fn};

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

const STACK_TIMEOUT: Duration = Duration::from_secs(30);
const ALLOC_PROBE_CALLS: u64 = 10_000;

// ── proxima stages ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy)]
struct Increment;

impl Pipe for Increment {
    type In = u64;
    type Out = u64;
    type Err = Infallible;

    fn call(&self, input: u64) -> impl Future<Output = Result<u64, Infallible>> {
        async move { Ok(input.wrapping_add(1)) }
    }
}

#[derive(Debug, Clone, Copy)]
struct Passthrough;

impl Pipe for Passthrough {
    type In = u64;
    type Out = u64;
    type Err = Infallible;

    fn call(&self, input: u64) -> impl Future<Output = Result<u64, Infallible>> {
        async move { Ok(input) }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rejected;

impl From<Infallible> for Rejected {
    fn from(never: Infallible) -> Self {
        match never {}
    }
}

#[derive(Debug, Clone, Copy)]
struct Reject;

impl Pipe for Reject {
    type In = u64;
    type Out = u64;
    type Err = Rejected;

    fn call(&self, _input: u64) -> impl Future<Output = Result<u64, Rejected>> {
        async move { Err(Rejected) }
    }
}

#[derive(Debug)]
enum DeadlineError<Inner> {
    Elapsed,
    Inner(Inner),
}

struct Deadline<Inner> {
    inner: Inner,
    limit: Duration,
}

impl<Inner: Pipe> Pipe for Deadline<Inner> {
    type In = Inner::In;
    type Out = Inner::Out;
    type Err = DeadlineError<Inner::Err>;

    fn call(&self, input: Self::In) -> impl Future<Output = Result<Self::Out, Self::Err>> {
        async move {
            match timeout(self.limit, self.inner.call(input)).await {
                Ok(result) => result.map_err(DeadlineError::Inner),
                Err(_elapsed) => Err(DeadlineError::Elapsed),
            }
        }
    }
}

fn proxima_chain_1() -> impl Pipe<In = u64, Out = u64, Err = Infallible> {
    Increment
}

fn proxima_chain_4() -> impl Pipe<In = u64, Out = u64, Err = Infallible> {
    Increment
        .and_then(Increment)
        .and_then(Increment)
        .and_then(Increment)
}

fn proxima_chain_16() -> impl Pipe<In = u64, Out = u64, Err = Infallible> {
    Increment
        .and_then(Increment)
        .and_then(Increment)
        .and_then(Increment)
        .and_then(Increment)
        .and_then(Increment)
        .and_then(Increment)
        .and_then(Increment)
        .and_then(Increment)
        .and_then(Increment)
        .and_then(Increment)
        .and_then(Increment)
        .and_then(Increment)
        .and_then(Increment)
        .and_then(Increment)
        .and_then(Increment)
}

fn proxima_stack() -> impl Pipe<In = u64, Out = u64, Err = DeadlineError<Infallible>> {
    Deadline {
        inner: Increment.and_then(Passthrough),
        limit: STACK_TIMEOUT,
    }
}

fn proxima_error_path() -> impl Pipe<In = u64, Out = u64, Err = Rejected> {
    Increment
        .and_then(Increment)
        .and_then(Increment)
        .and_then(Reject)
}

// ── tower stages ─────────────────────────────────────────────────────────────

fn increment(input: u64) -> u64 {
    input.wrapping_add(1)
}

async fn terminal(input: u64) -> Result<u64, Infallible> {
    Ok(input.wrapping_add(1))
}

async fn passthrough(input: u64) -> Result<u64, Infallible> {
    Ok(input)
}

async fn reject(_input: u64) -> Result<u64, Rejected> {
    Err(Rejected)
}

fn tower_chain_1() -> impl Service<u64, Response = u64, Error = Infallible> {
    ServiceBuilder::new().service(service_fn(terminal))
}

fn tower_chain_4() -> impl Service<u64, Response = u64, Error = Infallible> {
    ServiceBuilder::new()
        .map_request(increment)
        .map_request(increment)
        .map_request(increment)
        .service(service_fn(terminal))
}

fn tower_chain_16() -> impl Service<u64, Response = u64, Error = Infallible> {
    ServiceBuilder::new()
        .map_request(increment)
        .map_request(increment)
        .map_request(increment)
        .map_request(increment)
        .map_request(increment)
        .map_request(increment)
        .map_request(increment)
        .map_request(increment)
        .map_request(increment)
        .map_request(increment)
        .map_request(increment)
        .map_request(increment)
        .map_request(increment)
        .map_request(increment)
        .map_request(increment)
        .service(service_fn(terminal))
}

fn tower_stack() -> impl Service<u64, Response = u64, Error = BoxError> {
    ServiceBuilder::new()
        .timeout(STACK_TIMEOUT)
        .map_request(increment)
        .service(service_fn(passthrough))
}

fn tower_error_path() -> impl Service<u64, Response = u64, Error = Rejected> {
    ServiceBuilder::new()
        .map_request(increment)
        .map_request(increment)
        .map_request(increment)
        .service(service_fn(reject))
}

// ── drivers: one loop per side, inside one runtime.block_on ──────────────────

fn drive_pipe<P>(runtime: &Runtime, pipe: &P, iters: u64) -> Duration
where
    P: Pipe<In = u64, Out = u64>,
{
    runtime.block_on(async {
        let start = Instant::now();
        for index in 0..iters {
            black_box(pipe.call(black_box(index)).await.ok());
        }
        start.elapsed()
    })
}

fn drive_tower_ready_call<S>(runtime: &Runtime, service: &mut S, iters: u64) -> Duration
where
    S: Service<u64, Response = u64>,
{
    runtime.block_on(async {
        let start = Instant::now();
        for index in 0..iters {
            let Ok(ready) = service.ready().await else {
                continue;
            };
            black_box(ready.call(black_box(index)).await.ok());
        }
        start.elapsed()
    })
}

fn drive_tower_call_only<S>(runtime: &Runtime, service: &mut S, iters: u64) -> Duration
where
    S: Service<u64, Response = u64>,
{
    runtime.block_on(async {
        let start = Instant::now();
        for index in 0..iters {
            black_box(service.call(black_box(index)).await.ok());
        }
        start.elapsed()
    })
}

// ── setup-time checks: arms must compute the same answers ────────────────────

fn first_pipe<P: Pipe<In = u64, Out = u64>>(
    runtime: &Runtime,
    pipe: &P,
    input: u64,
) -> Option<u64> {
    runtime.block_on(async { pipe.call(input).await.ok() })
}

fn first_tower<S: Service<u64, Response = u64>>(
    runtime: &Runtime,
    service: &mut S,
    input: u64,
) -> Option<u64> {
    runtime.block_on(async { service.ready().await.ok()?.call(input).await.ok() })
}

fn assert_arms_agree(runtime: &Runtime) {
    let probe = 1_000_u64;
    assert_eq!(
        first_pipe(runtime, &proxima_chain_1(), probe),
        Some(probe + 1)
    );
    assert_eq!(
        first_pipe(runtime, &proxima_chain_4(), probe),
        Some(probe + 4)
    );
    assert_eq!(
        first_pipe(runtime, &proxima_chain_16(), probe),
        Some(probe + 16)
    );
    assert_eq!(
        first_pipe(runtime, &proxima_stack(), probe),
        Some(probe + 1)
    );
    assert_eq!(first_pipe(runtime, &proxima_error_path(), probe), None);
    assert_eq!(
        first_tower(runtime, &mut tower_chain_1(), probe),
        Some(probe + 1)
    );
    assert_eq!(
        first_tower(runtime, &mut tower_chain_4(), probe),
        Some(probe + 4)
    );
    assert_eq!(
        first_tower(runtime, &mut tower_chain_16(), probe),
        Some(probe + 16)
    );
    assert_eq!(
        first_tower(runtime, &mut tower_stack(), probe),
        Some(probe + 1)
    );
    assert_eq!(first_tower(runtime, &mut tower_error_path(), probe), None);
}

// ── allocation probe: allocations over N calls minus allocations over 0 calls ─

fn allocs_over_probe(mut drive: impl FnMut(u64) -> Duration) -> usize {
    drive(1);
    let before_empty = allocations();
    drive(0);
    let empty = allocations() - before_empty;
    let before_loop = allocations();
    drive(ALLOC_PROBE_CALLS);
    (allocations() - before_loop).saturating_sub(empty)
}

fn report_allocations(runtime: &Runtime) {
    let pipe_1 = proxima_chain_1();
    let pipe_4 = proxima_chain_4();
    let pipe_16 = proxima_chain_16();
    let pipe_stack = proxima_stack();
    let pipe_error = proxima_error_path();
    let mut tower_1 = tower_chain_1();
    let mut tower_4 = tower_chain_4();
    let mut tower_16 = tower_chain_16();
    let mut tower_stack_service = tower_stack();
    let mut tower_error = tower_error_path();

    eprintln!(
        "allocations over {ALLOC_PROBE_CALLS} calls, proxima: x1={} x4={} x16={} stack={} error={}",
        allocs_over_probe(|iters| drive_pipe(runtime, &pipe_1, iters)),
        allocs_over_probe(|iters| drive_pipe(runtime, &pipe_4, iters)),
        allocs_over_probe(|iters| drive_pipe(runtime, &pipe_16, iters)),
        allocs_over_probe(|iters| drive_pipe(runtime, &pipe_stack, iters)),
        allocs_over_probe(|iters| drive_pipe(runtime, &pipe_error, iters)),
    );
    eprintln!(
        "allocations over {ALLOC_PROBE_CALLS} calls, tower ready+call: x1={} x4={} x16={} stack={} error={}",
        allocs_over_probe(|iters| drive_tower_ready_call(runtime, &mut tower_1, iters)),
        allocs_over_probe(|iters| drive_tower_ready_call(runtime, &mut tower_4, iters)),
        allocs_over_probe(|iters| drive_tower_ready_call(runtime, &mut tower_16, iters)),
        allocs_over_probe(|iters| drive_tower_ready_call(runtime, &mut tower_stack_service, iters)),
        allocs_over_probe(|iters| drive_tower_ready_call(runtime, &mut tower_error, iters)),
    );
}

// ── criterion groups ─────────────────────────────────────────────────────────

fn build_runtime() -> Runtime {
    Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("tokio current-thread runtime with time driver")
}

fn chain_arms<P, S>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    runtime: &Runtime,
    label: &str,
    pipe: &P,
    service: &mut S,
) where
    P: Pipe<In = u64, Out = u64>,
    S: Service<u64, Response = u64>,
{
    group.bench_function(
        BenchmarkId::new("design-favors:ours/proxima_AndThen", label),
        |bencher| bencher.iter_custom(|iters| drive_pipe(runtime, pipe, iters)),
    );
    group.bench_function(
        BenchmarkId::new(
            "design-favors:incumbent/tower_ServiceBuilder_ready_call",
            label,
        ),
        |bencher| bencher.iter_custom(|iters| drive_tower_ready_call(runtime, service, iters)),
    );
    group.bench_function(
        BenchmarkId::new(
            "design-favors:incumbent/tower_ServiceBuilder_call_only",
            label,
        ),
        |bencher| bencher.iter_custom(|iters| drive_tower_call_only(runtime, service, iters)),
    );
}

fn bench_chain(criterion: &mut Criterion, runtime: &Runtime) {
    let mut group = criterion.benchmark_group("pipe_vs_tower_chain");
    group.throughput(Throughput::Elements(1));
    chain_arms(
        &mut group,
        runtime,
        "x1",
        &proxima_chain_1(),
        &mut tower_chain_1(),
    );
    chain_arms(
        &mut group,
        runtime,
        "x4",
        &proxima_chain_4(),
        &mut tower_chain_4(),
    );
    chain_arms(
        &mut group,
        runtime,
        "x16",
        &proxima_chain_16(),
        &mut tower_chain_16(),
    );
    group.finish();
}

fn bench_stack(criterion: &mut Criterion, runtime: &Runtime) {
    let mut group = criterion.benchmark_group("pipe_vs_tower_stack_timeout_map_request");
    group.throughput(Throughput::Elements(1));

    let pipe = proxima_stack();
    group.bench_function(
        BenchmarkId::new("design-favors:ours/proxima_Deadline_AndThen", "x1"),
        |bencher| bencher.iter_custom(|iters| drive_pipe(runtime, &pipe, iters)),
    );
    let mut service = tower_stack();
    group.bench_function(
        BenchmarkId::new(
            "design-favors:incumbent/tower_timeout_map_request_ready_call",
            "x1",
        ),
        |bencher| bencher.iter_custom(|iters| drive_tower_ready_call(runtime, &mut service, iters)),
    );
    group.finish();
}

fn bench_error_path(criterion: &mut Criterion, runtime: &Runtime) {
    let mut group = criterion.benchmark_group("pipe_vs_tower_error_path");
    group.throughput(Throughput::Elements(1));

    let pipe = proxima_error_path();
    group.bench_function(
        BenchmarkId::new("design-favors:ours/proxima_AndThen_reject", "x4"),
        |bencher| bencher.iter_custom(|iters| drive_pipe(runtime, &pipe, iters)),
    );
    let mut service = tower_error_path();
    group.bench_function(
        BenchmarkId::new(
            "design-favors:incumbent/tower_ServiceBuilder_reject_ready_call",
            "x4",
        ),
        |bencher| bencher.iter_custom(|iters| drive_tower_ready_call(runtime, &mut service, iters)),
    );
    group.finish();
}

fn bench_all(criterion: &mut Criterion) {
    let runtime = build_runtime();
    assert_arms_agree(&runtime);
    report_allocations(&runtime);
    bench_chain(criterion, &runtime);
    bench_stack(criterion, &runtime);
    bench_error_path(criterion, &runtime);
}

criterion_group!(benches, bench_all);
criterion_main!(benches);
