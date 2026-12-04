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

use std::cell::Cell;
use std::convert::Infallible;
use std::future::{Future, Ready, poll_fn, ready};
use std::hint::black_box;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::Poll;
use std::time::{Duration, Instant};

use bytes::Bytes;

use criterion::measurement::WallTime;
use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main,
};
use proxima_core::ProximaError;
use proxima_core::time::timeout;
use proxima_macros::piped;
use proxima_primitives::pipe::capabilities::{Clock, Retryable};
use proxima_primitives::pipe::rate_limit::{
    KeyExtractor, RateLimit, RateLimitCaps, TokenBucketConfig,
};
use proxima_primitives::pipe::resilience::{Backoff, Jitter, Retry, RetryController};
use proxima_primitives::pipe::retry_rules::RetryRules;
use proxima_primitives::pipe::{AllOrNothing, FanOut, Pipe, PipeExt, Request, Response, SendPipe};
use proxima_test::alloc_count::{CountingAllocator, allocations};
use tokio::runtime::{Builder, Runtime};
use tower::retry::Policy;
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

// ── job arms: sync map, retry, rate limit, filter then fan out ───────────────
//
// Allocation budget (stated before measuring): hot path 0 per call for the
// sync-map arm; retry 0 per call; rate limit and filter+fan-out may allocate
// per call (a `Request`, a `Response`, tower's boxed filter error, the
// `FanOut` sink-list `Arc` clone is a refcount bump); the allocation probe
// below prints what each arm actually does.

// the proxima sync form: a plain (non-async) closure lifted by `pipe!` runs
// inline and is wrapped in `core::future::ready`, the same shape as tower's
// synchronous `map_request` closure. no `async` block per stage.
fn sync_increment() -> impl Pipe<In = u64, Out = u64, Err = Infallible> {
    proxima_macros::pipe!(|input: u64| -> Result<u64, Infallible> { Ok(input.wrapping_add(1)) })
}

fn proxima_sync_chain_1() -> impl Pipe<In = u64, Out = u64, Err = Infallible> {
    sync_increment()
}

fn proxima_sync_chain_4() -> impl Pipe<In = u64, Out = u64, Err = Infallible> {
    sync_increment()
        .and_then(sync_increment())
        .and_then(sync_increment())
        .and_then(sync_increment())
}

fn proxima_sync_chain_16() -> impl Pipe<In = u64, Out = u64, Err = Infallible> {
    proxima_sync_chain_4()
        .and_then(proxima_sync_chain_4())
        .and_then(proxima_sync_chain_4())
        .and_then(proxima_sync_chain_4())
}

const RETRY_FAILURES: u32 = 3;

// a clock that never waits and never advances: the "no-op clock" of the job.
#[derive(Debug, Clone, Copy)]
struct NoopClock;

impl Clock for NoopClock {
    type Delay = Ready<()>;

    fn now_nanos(&self) -> u64 {
        0
    }

    fn delay(&self, _dur: Duration) -> Ready<()> {
        ready(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Attempted {
    status: Option<u16>,
    attempt: u32,
}

impl Retryable for Attempted {
    fn retry_status(&self) -> Option<u16> {
        self.status
    }

    fn is_success(&self) -> bool {
        self.status.is_none()
    }
}

// fails (503) `failures` times, then succeeds, then starts over; `attempt` in
// the output is the 1-based call count of the winning call.
struct Flaky {
    failures: u32,
    seen: Cell<u32>,
}

impl Pipe for Flaky {
    type In = u64;
    type Out = Attempted;
    type Err = Infallible;

    fn call(&self, _input: u64) -> impl Future<Output = Result<Attempted, Infallible>> {
        let seen = self.seen.get();
        let succeeds = seen >= self.failures;
        self.seen.set(if succeeds { 0 } else { seen + 1 });
        ready(Ok(Attempted {
            status: if succeeds { None } else { Some(503) },
            attempt: seen + 1,
        }))
    }
}

fn proxima_retry() -> impl Pipe<In = u64, Out = Attempted, Err = Infallible> {
    Retry::new(
        Flaky {
            failures: RETRY_FAILURES,
            seen: Cell::new(0),
        },
        RetryController {
            rules: RetryRules::default(),
            backoff: Backoff::Constant(Duration::ZERO),
            jitter: Jitter::None,
            max_attempts: RETRY_FAILURES + 1,
            deadline: None,
        },
        NoopClock,
        7,
    )
}

#[derive(Debug, Clone)]
struct Attempts(u32);

impl<Res, Err> Policy<u64, Res, Err> for Attempts {
    type Future = Ready<()>;

    fn retry(&mut self, _req: &mut u64, result: &mut Result<Res, Err>) -> Option<Ready<()>> {
        match result {
            Ok(_) => None,
            Err(_) if self.0 > 0 => {
                self.0 -= 1;
                Some(ready(()))
            }
            Err(_) => None,
        }
    }

    fn clone_request(&mut self, req: &u64) -> Option<u64> {
        Some(*req)
    }
}

fn tower_retry() -> impl Service<u64, Response = u32, Error = &'static str> {
    let seen = Rc::new(Cell::new(0u32));
    ServiceBuilder::new()
        .retry(Attempts(RETRY_FAILURES))
        .service(service_fn(move |_input: u64| {
            let current = seen.get();
            let succeeds = current >= RETRY_FAILURES;
            seen.set(if succeeds { 0 } else { current + 1 });
            ready(if succeeds {
                Ok(current + 1)
            } else {
                Err("unavailable")
            })
        }))
}

const RATE_ADMIT: u64 = 8;

// the default 100k-key table allocates ~262k slots per limiter and the bench
// rebuilds one per round, which made setup dwarf the timed requests.
const LIMITER_MAX_KEYS: usize = 16;

#[piped(send, name = Backend)]
async fn respond_ok(_request: Request<Bytes>) -> Result<Response<Bytes>, ProximaError> {
    Ok(Response::ok("ok"))
}

fn get_request() -> Request<Bytes> {
    Request::builder()
        .method("GET")
        .path("/orders")
        .build()
        .expect("request builder")
}

fn proxima_limiter() -> RateLimit<Backend, KeyExtractor, NoopClock> {
    RateLimit::with_clock(
        Backend,
        TokenBucketConfig {
            capacity: RATE_ADMIT,
            refill_per_sec: 0,
        },
        KeyExtractor::ConstantKey("global".into()),
        RateLimitCaps {
            max_keys: LIMITER_MAX_KEYS,
            ..RateLimitCaps::default()
        },
        NoopClock,
    )
}

fn tower_limiter() -> impl Service<Request<Bytes>, Response = Response<Bytes>, Error = Infallible> {
    ServiceBuilder::new()
        .rate_limit(RATE_ADMIT, Duration::from_secs(3600))
        .service(service_fn(|_request: Request<Bytes>| {
            ready(Ok::<_, Infallible>(Response::ok("ok")))
        }))
}

// one round: 2 x RATE_ADMIT requests, the first RATE_ADMIT are admitted and
// the rest refused. returns (admitted, rejected).
async fn proxima_rate_round(limiter: &RateLimit<Backend, KeyExtractor, NoopClock>) -> (u64, u64) {
    let (mut admitted, mut rejected) = (0, 0);
    for _ in 0..RATE_ADMIT * 2 {
        let response = SendPipe::call(limiter, black_box(get_request()))
            .await
            .expect("limiter renders its own refusal");
        match response.status {
            200 => admitted += 1,
            429 => rejected += 1,
            other => panic!("unexpected status {other}"),
        }
    }
    (admitted, rejected)
}

// tower does not refuse: a limited service answers `Pending` from poll_ready
// (tower-0.5.3/src/limit/rate/service.rs:71-78). one poll with a no-op waker
// that comes back `Pending` is counted as the refusal, so the two sides count
// the same events; the scope difference is that proxima also builds and
// returns a 429 `Response`.
async fn tower_rate_round<S>(service: &mut S) -> (u64, u64)
where
    S: Service<Request<Bytes>, Response = Response<Bytes>, Error = Infallible>,
{
    let (mut admitted, mut rejected) = (0, 0);
    for _ in 0..RATE_ADMIT * 2 {
        let request = black_box(get_request());
        match poll_fn(|cx| Poll::Ready(service.poll_ready(cx))).await {
            Poll::Ready(Ok(())) => {
                let response = service.call(request).await.expect("infallible");
                assert_eq!(response.status, 200);
                admitted += 1;
            }
            Poll::Ready(Err(never)) => match never {},
            Poll::Pending => rejected += 1,
        }
    }
    (admitted, rejected)
}

const FANOUT_SINKS: usize = 8;

#[derive(Debug, PartialEq, Eq)]
struct Odd;

impl std::fmt::Display for Odd {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("odd input refused")
    }
}

impl std::error::Error for Odd {}

#[derive(Clone)]
struct CountSink(Arc<AtomicU64>);

impl Pipe for CountSink {
    type In = u64;
    type Out = ();
    type Err = Odd;

    fn call(&self, input: u64) -> impl Future<Output = Result<(), Odd>> {
        self.0.fetch_add(input, Ordering::Relaxed);
        ready(Ok(()))
    }
}

fn new_counters() -> Vec<Arc<AtomicU64>> {
    (0..FANOUT_SINKS)
        .map(|_| Arc::new(AtomicU64::new(0)))
        .collect()
}

fn proxima_filter_fanout(
    counters: &[Arc<AtomicU64>],
) -> impl Pipe<In = u64, Out = (), Err = Odd> + use<> {
    let sinks = counters.iter().cloned().map(CountSink).collect();
    FanOut::<_, AllOrNothing>::new(sinks).filter(proxima_macros::filter!(
        |input: u64| -> Result<u64, Odd> {
            if input.is_multiple_of(2) {
                Ok(input)
            } else {
                Err(Odd)
            }
        }
    ))
}

// tower has no fan-out layer, so this side is built by hand: `filter` is
// tower's own layer, and the "fan out" is a plain loop over the sinks inside
// the terminal service. it is the closest tower shape, not a tower primitive.
fn tower_filter_fanout(
    counters: &[Arc<AtomicU64>],
) -> impl Service<u64, Response = (), Error = BoxError> + use<> {
    let sinks: Vec<Arc<AtomicU64>> = counters.to_vec();
    ServiceBuilder::new()
        .filter(|input: u64| {
            if input.is_multiple_of(2) {
                Ok(input)
            } else {
                Err(Odd)
            }
        })
        .service(service_fn(move |input: u64| {
            for sink in &sinks {
                sink.fetch_add(input, Ordering::Relaxed);
            }
            ready(Ok::<(), BoxError>(()))
        }))
}

fn drive_job_pipe<P>(runtime: &Runtime, pipe: &P, iters: u64) -> Duration
where
    P: Pipe<In = u64>,
{
    runtime.block_on(async {
        let start = Instant::now();
        for index in 0..iters {
            black_box(pipe.call(black_box(index)).await.ok());
        }
        start.elapsed()
    })
}

fn drive_job_tower<S>(runtime: &Runtime, service: &mut S, iters: u64) -> Duration
where
    S: Service<u64>,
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

// rebuilding the limiter is setup and is not timed; only the 2 x RATE_ADMIT
// requests of a round are.
fn drive_proxima_rate(runtime: &Runtime, iters: u64) -> Duration {
    runtime.block_on(async {
        let mut total = Duration::ZERO;
        for _ in 0..iters {
            let limiter = proxima_limiter();
            let start = Instant::now();
            black_box(proxima_rate_round(&limiter).await);
            total += start.elapsed();
        }
        total
    })
}

fn drive_tower_rate(runtime: &Runtime, iters: u64) -> Duration {
    runtime.block_on(async {
        let mut total = Duration::ZERO;
        for _ in 0..iters {
            let mut service = tower_limiter();
            let start = Instant::now();
            black_box(tower_rate_round(&mut service).await);
            total += start.elapsed();
        }
        total
    })
}

fn assert_job_arms_agree(runtime: &Runtime) {
    let probe = 1_000_u64;
    assert_eq!(
        first_pipe(runtime, &proxima_sync_chain_1(), probe),
        Some(probe + 1)
    );
    assert_eq!(
        first_pipe(runtime, &proxima_sync_chain_4(), probe),
        Some(probe + 4)
    );
    assert_eq!(
        first_pipe(runtime, &proxima_sync_chain_16(), probe),
        Some(probe + 16)
    );

    let winning_attempt = RETRY_FAILURES + 1;
    let proxima_retried = runtime.block_on(async { proxima_retry().call(probe).await.ok() });
    assert_eq!(
        proxima_retried.map(|out| out.attempt),
        Some(winning_attempt)
    );
    assert_eq!(proxima_retried.and_then(|out| out.status), None);
    let tower_retried = runtime.block_on(async {
        let mut service = tower_retry();
        service.ready().await.ok()?.call(probe).await.ok()
    });
    assert_eq!(tower_retried, Some(winning_attempt));

    let proxima_rates = runtime.block_on(proxima_rate_round(&proxima_limiter()));
    let tower_rates = runtime.block_on(async {
        let mut service = tower_limiter();
        tower_rate_round(&mut service).await
    });
    assert_eq!(proxima_rates, (RATE_ADMIT, RATE_ADMIT));
    assert_eq!(tower_rates, proxima_rates);

    assert_filter_fanout_agree(runtime);
}

// inputs 0..4: 0 and 2 are admitted, 1 and 3 are refused; every sink must end
// holding 0 + 2 on both sides.
fn assert_filter_fanout_agree(runtime: &Runtime) {
    let proxima_counters = new_counters();
    let pipe = proxima_filter_fanout(&proxima_counters);
    let proxima_results: Vec<bool> = runtime.block_on(async { collect_ok(&pipe, 0..4).await });
    let tower_counters = new_counters();
    let mut service = tower_filter_fanout(&tower_counters);
    let tower_results: Vec<bool> = runtime.block_on(async {
        let mut results = Vec::new();
        for input in 0..4_u64 {
            results.push(
                service
                    .ready()
                    .await
                    .expect("ready")
                    .call(input)
                    .await
                    .is_ok(),
            );
        }
        results
    });
    assert_eq!(proxima_results, vec![true, false, true, false]);
    assert_eq!(tower_results, proxima_results);
    for counter in proxima_counters.iter().chain(tower_counters.iter()) {
        assert_eq!(counter.load(Ordering::Relaxed), 2);
    }
}

async fn collect_ok<P: Pipe<In = u64>>(pipe: &P, inputs: core::ops::Range<u64>) -> Vec<bool> {
    let mut results = Vec::new();
    for input in inputs {
        results.push(pipe.call(input).await.is_ok());
    }
    results
}

fn report_job_allocations(runtime: &Runtime) {
    let sync_1 = proxima_sync_chain_1();
    let sync_4 = proxima_sync_chain_4();
    let sync_16 = proxima_sync_chain_16();
    let retry_pipe = proxima_retry();
    let mut retry_service = tower_retry();
    let counters = new_counters();
    let fanout_pipe = proxima_filter_fanout(&counters);
    let mut fanout_service = tower_filter_fanout(&new_counters());
    eprintln!(
        "allocations over {ALLOC_PROBE_CALLS} calls, proxima sync map: x1={} x4={} x16={}",
        allocs_over_probe(|iters| drive_job_pipe(runtime, &sync_1, iters)),
        allocs_over_probe(|iters| drive_job_pipe(runtime, &sync_4, iters)),
        allocs_over_probe(|iters| drive_job_pipe(runtime, &sync_16, iters)),
    );
    eprintln!(
        "allocations over {ALLOC_PROBE_CALLS} calls, retry ({RETRY_FAILURES} failures then success): proxima={} tower={}",
        allocs_over_probe(|iters| drive_job_pipe(runtime, &retry_pipe, iters)),
        allocs_over_probe(|iters| drive_job_tower(runtime, &mut retry_service, iters)),
    );
    eprintln!(
        "allocations over {ALLOC_PROBE_CALLS} calls, filter then fan out to {FANOUT_SINKS}: proxima={} tower={}",
        allocs_over_probe(|iters| drive_job_pipe(runtime, &fanout_pipe, iters)),
        allocs_over_probe(|iters| drive_job_tower(runtime, &mut fanout_service, iters)),
    );
    eprintln!(
        "allocations over {ALLOC_PROBE_CALLS} rate-limit rounds of {} requests: proxima={} tower={}",
        RATE_ADMIT * 2,
        allocs_over_probe(|iters| drive_proxima_rate(runtime, iters)),
        allocs_over_probe(|iters| drive_tower_rate(runtime, iters)),
    );
}

fn bench_sync_map(group: &mut BenchmarkGroup<'_, WallTime>, runtime: &Runtime) {
    let sync_1 = proxima_sync_chain_1();
    let sync_4 = proxima_sync_chain_4();
    let sync_16 = proxima_sync_chain_16();
    group.bench_function(
        BenchmarkId::new("design-favors:ours/proxima_AndThen_sync_pipe", "x1"),
        |bencher| bencher.iter_custom(|iters| drive_job_pipe(runtime, &sync_1, iters)),
    );
    group.bench_function(
        BenchmarkId::new("design-favors:ours/proxima_AndThen_sync_pipe", "x4"),
        |bencher| bencher.iter_custom(|iters| drive_job_pipe(runtime, &sync_4, iters)),
    );
    group.bench_function(
        BenchmarkId::new("design-favors:ours/proxima_AndThen_sync_pipe", "x16"),
        |bencher| bencher.iter_custom(|iters| drive_job_pipe(runtime, &sync_16, iters)),
    );
}

fn bench_retry(criterion: &mut Criterion, runtime: &Runtime) {
    let mut group = criterion.benchmark_group("tower_job/retry");
    group.throughput(Throughput::Elements(1));
    let pipe = proxima_retry();
    group.bench_function("proxima", |bencher| {
        bencher.iter_custom(|iters| drive_job_pipe(runtime, &pipe, iters))
    });
    let mut service = tower_retry();
    group.bench_function("tower", |bencher| {
        bencher.iter_custom(|iters| drive_job_tower(runtime, &mut service, iters))
    });
    group.finish();
}

fn bench_rate_limit(criterion: &mut Criterion, runtime: &Runtime) {
    let mut group = criterion.benchmark_group("tower_job/rate_limit");
    group.throughput(Throughput::Elements(RATE_ADMIT * 2));
    group.bench_function("proxima", |bencher| {
        bencher.iter_custom(|iters| drive_proxima_rate(runtime, iters))
    });
    group.bench_function("tower", |bencher| {
        bencher.iter_custom(|iters| drive_tower_rate(runtime, iters))
    });
    group.finish();
}

fn bench_filter_fanout(criterion: &mut Criterion, runtime: &Runtime) {
    let mut group = criterion.benchmark_group("tower_job/filter_fanout");
    group.throughput(Throughput::Elements(1));
    let counters = new_counters();
    let pipe = proxima_filter_fanout(&counters);
    group.bench_function("proxima", |bencher| {
        bencher.iter_custom(|iters| drive_job_pipe(runtime, &pipe, iters))
    });
    let mut service = tower_filter_fanout(&new_counters());
    group.bench_function("tower_filter_plus_loop", |bencher| {
        bencher.iter_custom(|iters| drive_job_tower(runtime, &mut service, iters))
    });
    group.finish();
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
    bench_sync_map(&mut group, runtime);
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
    assert_job_arms_agree(&runtime);
    report_allocations(&runtime);
    report_job_allocations(&runtime);
    bench_chain(criterion, &runtime);
    bench_stack(criterion, &runtime);
    bench_error_path(criterion, &runtime);
    bench_retry(criterion, &runtime);
    bench_rate_limit(criterion, &runtime);
    bench_filter_fanout(criterion, &runtime);
}

criterion_group!(benches, bench_all);
criterion_main!(benches);
