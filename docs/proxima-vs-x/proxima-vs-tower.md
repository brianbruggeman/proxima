# proxima vs tower

Counterpart: the `Pipe` trait in proxima-primitives (`In -> Result<Out, Err>`,
async) and the combinators and patterns built on it in proxima-primitives and
proxima-patterns. Incumbent: tower 0.5.3, `tower-service` 0.3.3, `tower-layer`
0.3.3, read from `<cargo registry src>/index.crates.io-1949cf8c6b5b557f/`
(a 0.5.2 copy is also there; 0.5.3 is the one in `./Cargo.lock:7068-7069`).

tower is a direct dependency of one proxima manifest, as a dev-dependency of
`proxima-primitives` with features `util` and `timeout`
(`proxima-primitives/Cargo.toml:215`; `./Cargo.lock:5109`), added for the
compare bench below. Everywhere else it is in `./Cargo.lock` only
transitively, through `axum` (`./Cargo.lock:462`), `tonic`
(`./Cargo.lock:7050`) and `reqwest` (`./Cargo.lock:5915`). `grep -rn '^tower'
--include=Cargo.toml .` over the workspace (excluding `.wt/`, `target/`) finds
that one manifest entry.

## Use it

You know tower: a `Layer` wraps a `Service`, and `ServiceBuilder` stacks layers. This section does each of those jobs with proxima, tower's own doc example first and proxima's code second. Every proxima block is copied from an in-tree example, test or library file, and the citation under it gives the file and lines. `// ...` marks lines left out. tower's doc examples have their `///` prefixes removed and nothing else changed.

The one idea you need first: proxima has no `Layer` and no `ServiceBuilder` (`grep -rnE 'trait Layer|struct ServiceBuilder' src proxima-primitives/src proxima-patterns/src` finds none). A middleware is a pipe that owns the pipe it wraps, so building a stack means nesting values, outermost first. The wrapper is the layer and the nesting is the builder. The jobs below differ only in which wrapper goes around the inner pipe.

### 1. Timeout

tower:

```rust
async fn handle(request: &'static str) -> Result<&'static str, BoxError> {
   Ok(request)
}

let svc = ServiceBuilder::new()
    .buffer(1024)
    .timeout(Duration::from_secs(10))
    .service_fn(handle);
```

Source: tower `handle` (`tower-0.5.3/src/builder/mod.rs:520-527`).

proxima has no `Timeout` wrapper pipe. It has a function that races any future against a timer, `proxima::time::timeout` (`timeout`, `proxima-core/src/time/mod.rs:178-183`), re-exported at `src/lib.rs:208`. The one in-tree call:

```rust
    let _ = proxima::time::timeout(Duration::from_secs(1), published.notified()).await;
```

Source: `proxima::time::timeout` (`examples/protocol_fleet.rs:365`). It returns `Err(Elapsed)` when the timer fires first (`proxima-core/src/time/mod.rs:176-177`). Run: `cargo run --example protocol_fleet --features http1-native,sync-wrappers,memcached-listener,memcached-client,dns-listener,dns-client,kafka-listener,kafka-client,mqtt-listener,mqtt-client,amqp-listener,amqp-client` (the manifest's own list, `./Cargo.toml:1963-1971`).

When the budget is a point in time shared by several steps rather than one call, use `Deadline` with an injected `Clock`. The example guards a future by hand:

```rust
struct DeadlineGuard<InnerFuture, ClockImpl: Clock> {
    inner: InnerFuture,
    clock: ClockImpl,
    deadline: Deadline,
    fired: Signal,
}
// ...
    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();

        if let Poll::Ready(output) = Pin::new(&mut this.inner).poll(context) {
            return Poll::Ready(Ok(output));
        }

        let now_nanos = this.clock.now_nanos();
        if this.deadline.expired(now_nanos) {
            this.fired.fire();
            return Poll::Ready(Err(DeadlineExceeded { now_nanos }));
        }

        Poll::Pending
    }
```

Source: `DeadlineGuard` (`examples/deadline/main.rs:138-166`). The guard is defined in the example; the library part is `Deadline::new(now_nanos, budget)` (`new`, `proxima-primitives/src/pipe/resilience/deadline.rs:14`) and `Deadline::expired(now_nanos)` (`expired`, `proxima-primitives/src/pipe/resilience/deadline.rs:31`), which read no clock themselves. Run: `cargo run --example deadline` (`examples/deadline/main.rs:20`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima_Deadline_AndThen` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:1015`) / `tower_timeout_map_request_ready_call` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:1021`) `pipe_vs_tower_stack_timeout_map_request` at x1; proxima's `Deadline` is bench-local over `Increment.and_then(Passthrough)`, tower's is `ServiceBuilder::new().timeout(..).map_request(..)` | a timeout wrapper around a request that finishes on first poll. Neither timer is armed, so it times wrapper construction and the first-poll check, not timer firing (the bench's own header). Only that part of the job. | 19.506 ns | 38.360 ns | 0.51 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

### 2. Retry

tower, a `Policy` that retries errors up to a count, then `ServiceBuilder::retry(policy)` (`pub fn retry<P>`, `tower-0.5.3/src/builder/mod.rs:249`):

```rust
use tower::retry::Policy;
use std::future;

type Req = String;
type Res = String;

struct Attempts(usize);

impl<E> Policy<Req, Res, E> for Attempts {
    type Future = future::Ready<()>;

    fn retry(&mut self, req: &mut Req, result: &mut Result<Res, E>) -> Option<Self::Future> {
        match result {
            Ok(_) => {
                // Treat all `Response`s as success,
                // so don't retry...
                None
            },
            Err(_) => {
                // Treat all errors as failures...
                // But we limit the number of attempts...
                if self.0 > 0 {
                    // Try again!
                    self.0 -= 1;
                    Some(future::ready(()))
                } else {
                    // Used all our attempts, no retry...
                    None
                }
            }
        }
    }

    fn clone_request(&mut self, req: &Req) -> Option<Req> {
        Some(req.clone())
    }
}
```

Source: tower `Policy` (`tower-0.5.3/src/retry/policy.rs:8-44`).

proxima separates the decision from the loop. `RetryController` holds the rules, the backoff and the attempt cap, and `Retry` wraps a pipe and retries with backoff driven by a clock you pass in (`Retry`, `examples/any_listener_client_resilience.rs:13-17`). Two types are named `Retry`: this one is `proxima_primitives::pipe::resilience::Retry` (`Retry`, `proxima-primitives/src/pipe/resilience/retry_exec.rs:22`), and an HTTP-oriented `Retry<Inner, Clk>` sits beside it in `proxima_primitives::pipe::retry` (`Retry`, `proxima-primitives/src/pipe/retry.rs:135`). The example wraps a real h2 client and retries a 503 the listener shed. One thing to know: `Retry` takes the plain `Pipe` tier and `H2ClientUpstream` is a `SendPipe`, so the example adds a short bridge, `AsPipe`, local to the file (`AsPipe`, `examples/any_listener_client_resilience.rs:106-116`):

```rust
use proxima_primitives::pipe::clock::TimeClock;
use proxima_primitives::pipe::rate_limit::{KeyExtractor, RateLimit, TokenBucketConfig};
use proxima_primitives::pipe::resilience::{Backoff, Jitter, Retry, RetryController};
use proxima_primitives::pipe::retry_rules::RetryRules;
use proxima_primitives::pipe::{Pipe, SendPipe};
// ...
struct AsPipe<T>(T);

impl<T: SendPipe> Pipe for AsPipe<T> {
    type In = T::In;
    type Out = T::Out;
    type Err = T::Err;

    fn call(&self, input: Self::In) -> impl Future<Output = Result<Self::Out, Self::Err>> {
        self.0.call(input)
    }
}
// ...
    let resilient = Retry::new(
        AsPipe(client),
        RetryController {
            rules: RetryRules::default(), // 502/503/504 + real transport errors
            backoff: Backoff::Exponential {
                initial: Duration::from_millis(80),
                factor: 2,
                max: Duration::from_millis(400),
            },
            jitter: Jitter::None,
            max_attempts: 5,
            deadline: None,
        },
        TimeClock,
        7,
    );
```

Source: `TimeClock` (`examples/any_listener_client_resilience.rs:63-199`). Run: `cargo run --example any_listener_client_resilience --features http1-native` (`examples/any_listener_client_resilience.rs:47`).

The default rules retry 502, 503 and 504 and real transport errors (`examples/any_listener_client_resilience.rs:187`). Nothing is retried on a 200 (`examples/any_listener_client_resilience.rs:216-218`). A no-I/O version that shows each decision, `Done`, `Retry { after }` and `Exhausted`, with no clock and no sleep, is `examples/retry/main.rs`; run it with `cargo run --example retry`.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `tower_job/retry/proxima` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:906`) / `tower_job/retry/tower` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:910`) | one call that fails 3 times (503 on the proxima side, `Err` on tower's) and succeeds on the fourth attempt. proxima: `resilience::Retry` over a `RetryController` with `Backoff::Constant(0)`, `Jitter::None`, `max_attempts` 4 and a no-op clock whose delay is `ready(())` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:504-520`). tower: `ServiceBuilder::retry` with an `Attempts(3)` `Policy` whose retry future is `ready(())` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:544-558`). Both inner services are synchronous and `ready`, built outside the timer. The bench asserts the winning attempt is the fourth on both sides before timing. Scope: proxima's rules decide on the status (`RetryRules::default()`), tower's policy only counts `Err`s; the bench uses `resilience::Retry` the example uses, not the HTTP `Retry` at `proxima-primitives/src/pipe/retry.rs:135`. | rerun pending | rerun pending | rerun pending | 2026-12-04 | Apple M1 Max 10 cores, macOS 15.8 | 868d19dd733 | rerun pending |

### 3. Rate limit

tower, rate limiting as one layer in a builder:

```rust
ServiceBuilder::new()
    .buffer(5)
    .concurrency_limit(5)
    .rate_limit(5, Duration::from_secs(1))
    .service(svc);
```

Source: tower `ServiceBuilder` (`tower-0.5.3/src/builder/mod.rs:95-99`).

proxima's `RateLimit` is a keyed token bucket. The key picks the bucket: `ConstantKey` is one global bucket, other `KeyExtractor` values key it per caller. The bucket is refilled by an injected clock; `refill_per_sec: 0` below makes the example count calls and nothing else:

```rust
#[piped(send, name = Backend)]
async fn respond_ok(
    _request: Request<bytes::Bytes>,
) -> Result<Response<bytes::Bytes>, ProximaError> {
    Ok(Response::ok("ok"))
}
// ...
    let stack = RateLimit::new(
        Backend,
        TokenBucketConfig {
            capacity: 2,
            refill_per_sec: 0,
        },
        KeyExtractor::ConstantKey("global".into()),
    );
```

Source: `piped` (`examples/rate_limit/main.rs:83-103`). Run: `cargo run --example rate_limit` (`examples/rate_limit/main.rs:23`). The third call returns a 429 with a `retry-after` header (`examples/rate_limit/main.rs:112-123`): the limiter answers itself and does not call the inner pipe. A tower `RateLimit` instead returns `Pending` from `poll_ready` while it is limited, so the caller waits (`poll_ready`, `tower-0.5.3/src/limit/rate/service.rs:71-78`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `tower_job/rate_limit/proxima` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:919`) / `tower_job/rate_limit/tower` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:922`) | one round of 16 requests against a fresh limiter of 8 tokens and no refill: the first 8 are admitted, the last 8 refused. proxima: the page's `#[piped(send, name = Backend)]` backend under `RateLimit` with `ConstantKey` (`RateLimit::with_clock` and a no-op clock so refill is zero), each request built per attempt and answered 200 or 429 (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:579-593`). tower: `ServiceBuilder::rate_limit(8, 3600 s)`, each request built per attempt (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:595-601`). The bench asserts (8 admitted, 8 rejected) on both sides before timing. Scope: tower does not refuse, `poll_ready` answers `Pending`, so that side counts one `Pending` poll as the refusal while proxima also builds and returns a 429 `Response`. The limiter is rebuilt each round outside the timer, with `max_keys` 16 instead of the default 100000 so setup stays cheap. | rerun pending | rerun pending | rerun pending | 2026-12-04 | Apple M1 Max 10 cores, macOS 15.8 | 868d19dd733 | rerun pending |

### 4. map_request

tower:

```rust
let svc = ServiceBuilder::new()
     // Add a middleware that adds 1 to each request
    .map_request(|request: usize| request + 1)
    .service(svc);

let response = svc.oneshot(1).await?;
```

Source: tower `map_request` (`tower-0.5.3/src/builder/mod.rs:352-357`).

proxima: `and_then` runs the first pipe, then feeds its output to the second. A request mapper is the first pipe and the service is the second. `pipe!` lifts a closure into a pipe at the spot you write it:

```rust
async fn and_then_demo() {
    let increment = pipe!(|input: u64| -> Result<u64, Infallible> { Ok(input + 1) });
    let double = pipe!(|input: u64| -> Result<u64, Infallible> { Ok(input * 2) });
    let chain = increment.and_then(double);
    let out = Pipe::call(&chain, 5).await.expect("infallible");
    assert_eq!(out, 12);
    println!("and_then: 5 -> increment -> double -> {out}");
}
```

Source: `and_then_demo` (`examples/pipe_ergonomics/main.rs:32-39`). Run: `cargo run --example pipe_ergonomics` (`examples/pipe_ergonomics/main.rs:8`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima_AndThen` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:962`) / `tower_ServiceBuilder_ready_call` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:967`) `pipe_vs_tower_chain` at x1, x4, x16 in that order (one value per depth); tower driven as its contract requires, `ready().await?.call(..)` | `PipeExt::and_then` of x `Increment` stages against `map_request` layers over `service_fn`, one `u64` request through the stack, on one current-thread tokio runtime. In the chain rows tower's 15 `map_request` stages are synchronous closures over one async terminal (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:193-237`) while proxima's `Increment` stages are each an async Pipe (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:74-84`), so the x16 ratio measures async-stage composition against sync closures; a sync proxima map arm is queued as its own bench card. | 1.4496 ns / 9.5782 ns / 34.833 ns | 2.0685 ns / 2.0722 ns / 2.0707 ns | 0.70 / 4.62 / 16.82 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `proxima_AndThen` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:962`) / `tower_ServiceBuilder_call_only` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:974`) `pipe_vs_tower_chain` at x1, x4, x16; tower with `poll_ready` skipped, its best case and not a contract-valid drive | the same chains. In the chain rows tower's 15 `map_request` stages are synchronous closures over one async terminal (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:193-237`) while proxima's `Increment` stages are each an async Pipe (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:74-84`), so the x16 ratio measures async-stage composition against sync closures; a sync proxima map arm is queued as its own bench card. | 1.4496 ns / 9.5782 ns / 34.833 ns | 1.4495 ns / 1.4501 ns / 1.4493 ns | 1.00 / 6.61 / 24.03 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

### 5. A stack: ServiceBuilder

tower, layers added first see the request first (`tower-0.5.3/src/builder/mod.rs:26-28`):

```rust
ServiceBuilder::new()
    .concurrency_limit(10)
    .buffer(100)
    .service(svc)
```

Source: tower `ServiceBuilder` (`tower-0.5.3/src/builder/mod.rs:56-59`).

proxima: the outermost wrapper is the one you construct last, with the next one inside it. This gateway reads outside in as `Auth`, then `RoutingPipe`, then a `RateLimit` around a forwarding pipe:

```rust
    let api_forward: PipeHandle = into_handle(RateLimit::with_clock(
        ForwardPipe { client: api_client },
        TokenBucketConfig {
            capacity: RATE_LIMIT_CAPACITY,
            refill_per_sec: 0,
        },
        KeyExtractor::ConstantKey("api-upstream".into()),
        RateLimitCaps::default(),
        clock.clone(),
    ));
// ...
    let routed = RoutingPipe::new("gateway-router")
        .route("/api/{*rest}", api_forward)
        .fallback(web_forward);

    // wraps the router, so a rejected request never reaches routing or the
    // rate limit at all — the same short-circuit `filter` demonstrated.
    let gateway_pipe = Auth {
        inner: into_handle(routed),
        header: "authorization".to_string(),
        allow: BTreeSet::from([VALID_TOKEN.to_string()]),
        realm: Arc::from(b"gateway".as_slice()),
        on_unauthorized_status: 401,
        strip_prefix: Some("Bearer ".to_string()),
    };
```

Source: `api_forward` (`examples/gateway/main.rs:78-116`). Run: `cargo run --example gateway --features http1-native`. The header says plain `cargo run --example gateway` (`examples/gateway/main.rs:15`); the manifest entry requires `http1-native` (`./Cargo.toml:2010-2013`). A request `Auth` rejects never reaches routing or the rate limit (`examples/gateway/main.rs:107-108`).

A stack can also be ordered from config: `apply_middleware_stack` applies rate limit, then transform, then retry, then each `[[middleware]]` entry in order (`outer-to-inner`, `src/load.rs:1075-1077`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima_Deadline_AndThen` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:1015`) / `tower_timeout_map_request_ready_call` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:1021`) `pipe_vs_tower_stack_timeout_map_request` at x1, a timeout over a map-request over a terminal; proxima's `Deadline` is bench-local | the layered stack, success path, no timer armed. | 19.506 ns | 38.360 ns | 0.51 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `proxima_AndThen_reject` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:1035`) / `tower_ServiceBuilder_reject_ready_call` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:1041`) `pipe_vs_tower_error_path` at x4 | three increments then a stage that returns `Err`; the error crosses every stage on both sides. The stack's rejection path. | 9.1744 ns | 1.8648 ns | 4.92 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `proxima_AndThen` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:962`) / `tower_ServiceBuilder_ready_call` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:967`) `pipe_vs_tower_chain` at x1, x4, x16; success path through a `ServiceBuilder` stack of that many layers | the same chain rows as job 4. In the chain rows tower's 15 `map_request` stages are synchronous closures over one async terminal (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:193-237`) while proxima's `Increment` stages are each an async Pipe (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:74-84`), so the x16 ratio measures async-stage composition against sync closures; a sync proxima map arm is queued as its own bench card. | 1.4496 ns / 9.5782 ns / 34.833 ns | 2.0685 ns / 2.0722 ns / 2.0707 ns | 0.70 / 4.62 / 16.82 | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

### 6. filter and fanout

tower's `ServiceBuilder::filter(predicate)` rejects a request before the inner service sees it (`pub fn filter<P>`, `tower-0.5.3/src/builder/mod.rs:280`). tower 0.5.3 ships no code example for it; its module doc is prose (`tower-0.5.3/src/filter/mod.rs:1-8`). proxima's version, a predicate pipe that runs first and either admits or rejects:

```rust
// ---- 3. filter! + PipeExt::filter gates an inner pipe ----
#[derive(Debug, PartialEq, Eq)]
struct Odd;

async fn filter_demo() {
    let reject_odd = filter!(|input: u64| -> Result<u64, Odd> {
        if input.is_multiple_of(2) {
            Ok(input)
        } else {
            Err(Odd)
        }
    });
    let double = pipe!(|input: u64| -> Result<u64, Odd> { Ok(input * 2) });
    let gated = double.filter(reject_odd);

    let admitted = Pipe::call(&gated, 4).await.expect("4 is even");
    assert_eq!(admitted, 8);
    let rejected = Pipe::call(&gated, 3).await.expect_err("3 is odd");
    assert_eq!(rejected, Odd);
    println!("filter! : 4 -> {admitted}, 3 -> rejected({rejected:?})");
}
```

Source: `Odd` (`examples/pipe_ergonomics/main.rs:41-61`). Run: `cargo run --example pipe_ergonomics`.

`fanout!` sends one input to every arm. The example's arms print what they saw (`examples/pipe_ergonomics/main.rs:63-76`). This page does not claim a tower equivalent.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `tower_job/filter_fanout/proxima` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:933`) / `tower_job/filter_fanout/tower_filter_plus_loop` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:937`) | one `u64` through an even-only predicate and then to 8 counter sinks, inputs `0..iters` so half are refused. proxima: `FanOut` over 8 sink pipes, gated with `PipeExt::filter` and the page's `filter!` with `Odd` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:678-691`). tower: `ServiceBuilder::filter` with the same predicate over a `service_fn` that loops over the 8 sinks by hand, since tower has no fan-out layer (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:696-714`). The bench asserts the same admit and refuse sequence for inputs 0 to 3 and that every sink on both sides holds 2. Scope: tower's loop is a plain `for`, proxima's `FanOut` is the library fan-out under `AllOrNothing`, so the arms compare a library primitive against hand-written code. | rerun pending | rerun pending | rerun pending | 2026-12-04 | Apple M1 Max 10 cores, macOS 15.8 | 868d19dd733 | rerun pending |

### What proxima adds and lacks for these jobs

Lacks, in the order it hurts:

- **No `Layer` and no `ServiceBuilder`.** A stack is nested values, and the order is the nesting. The only flat list of middleware is the config route in job 5.
- **No `Timeout` pipe.** Only the future-level `proxima::time::timeout` and the `Deadline` value above (`grep -rnE 'struct (Timeout)' proxima-primitives/src proxima-patterns/src` finds none).
- **No `poll_ready`.** Backpressure is separate gate pipes (`Demand`, `CreditGate`, `BoundedQueue`); see the Answer table below. tower's rate limit and concurrency limit apply backpressure through `poll_ready` (`poll_ready`, `tower-0.5.3/src/limit/concurrency/service.rs:64`); proxima's `RateLimit` rejects with a 429 instead.
- **No `Buffer` and no p2c balancer.** The Answer table below has the greps.
- **`SendPipe` to `Pipe` needs a bridge.** `Retry` and `RateLimit` bound on the plain `Pipe` tier, and an I/O client is `SendPipe`-only; the example writes `AsPipe` for it (`examples/any_listener_client_resilience.rs:18-26`). A second answer is `Arc<Inner>`, which is `SendPipe + Clone` for the `RateLimit` case (`examples/any_listener_client_resilience.rs:124-127`).

Adds:

- **Time is injected.** `Retry`, `RateLimit` and `Deadline` read a `Clock` you pass in, so a test advances a `FakeClock` instead of sleeping (`FakeClock`, `examples/rate_limit/main.rs:162-173`; `FakeClock`, `examples/deadline/main.rs:38-65`). tower's timeout sleeps on tokio's clock (`tower-0.5.3/src/timeout/mod.rs:66`) and its rate limit does too (`tower-0.5.3/src/limit/rate/service.rs:43`).
- **The retry decision is a pure function.** `RetryController::on_outcome` returns `Done`, `Retry { after }` or `Exhausted` with no I/O (`on_outcome`, `examples/retry/main.rs:130-137`).
- **The rate is config.** `RateLimitConfig::builder()` builds the same limiter from data (`RateLimitConfig`, `examples/rate_limit/main.rs:129-152`).
- **The same wrapper wraps a server handler, a client and a forwarder.** `RateLimit` wraps a handler in `rate_limit`, an `H2ClientUpstream` in `any_listener_client_resilience`, and a `Client` forwarder in `gateway`.


## Answer table

| question | proxima | tower 0.5.3 |
|---|---|---|
| is proxima faster than tower | measured once, at commit 930bb0fcb18 on 2026-12-03: `proxima-primitives/benches/pipe_vs_tower_dispatch.rs` has proxima and tower arms, and the Measured table carries the numbers (the worst row is a 16-stage chain, 16.82x tower with `poll_ready`). Gaps names what it still does not cover | tower 0.5.3 |
| do I get `poll_ready` backpressure | no. proxima has no `poll_ready`; backpressure is separate gate pipes, `Demand`, `CreditGate`, `BoundedQueue` (row below) | yes, part of `Service`, `tower-service-0.3.3/src/lib.rs:340` |
| do I get `Layer`, `Timeout`, `Buffer`, p2c balancer | no `Layer` trait, no `Timeout` pipe, no `Buffer` service, no p2c balancer in proxima (greps in the rows below) | yes: `tower-layer-0.3.3/src/lib.rs:95`, `tower-0.5.3/src/timeout/mod.rs:19`, `tower-0.5.3/src/buffer/service.rs:19`, `tower-0.5.3/src/balance/p2c/service.rs:28` |
| core trait | `trait Pipe { type In; type Out; type Err: Debug + 'static; fn call(&self, input: In) -> impl Future<Output = Result<Out, Err>>; }` (`proxima-primitives/src/pipe/primitives.rs:91-101`) | `trait Service<Request> { type Response; type Error; type Future: Future<Output = Result<Response, Error>>; fn poll_ready(&mut self, cx) -> Poll<Result<(), Error>>; fn call(&mut self, req) -> Future; }` (`tower-service-0.3.3/src/lib.rs:311-355`) |
| receiver | `&self`: a pipe is shared, state is interior (`proxima-primitives/src/pipe/primitives.rs:101`) | `&mut self`: one caller at a time, clone to share (`tower-service-0.3.3/src/lib.rs:340,355`) |
| request type | associated type `In`, so one impl per pipe | trait generic `Service<Request>`, so one type can serve several request types |
| future type | return-position `impl Future`, no `Box` needed | associated `Future` type, often `Pin<Box<dyn Future>>` (`tower-service-0.3.3/src/lib.rs:57`) |
| cross-thread form | separate `SendPipe` whose pipe and future are `Send` (`proxima-primitives/src/pipe/primitives.rs:114-123`); standalone because RPITIT `Send` cannot be added by a subtrait on stable (`proxima-primitives/src/pipe/primitives.rs:104-113`) | `Send` is a bound the caller writes at the use site |
| readiness and backpressure | no `poll_ready`. `./Cargo.toml:1599-1600` calls the gate pattern "proxima's answer to tower's poll_ready": `Demand` is a dormancy gate checked synchronously at `call` entry (`proxima-primitives/src/pipe/demand.rs:1-12,25`), `CreditGate` awaits weighted capacity and holds it through the inner call (`credit_gate.rs:30-33`), `BoundedQueue` has a `FailMode` overflow policy (`proxima-primitives/src/pipe/bounded.rs:5-16`) | `poll_ready` is part of the trait; callers must see `Ready` before `call` (`tower-service-0.3.3/src/lib.rs:340`) |
| boxing | erased only on demand: `DynPipe` / `SendDynPipe` box the future and pin the error to `ProximaError` (`alloc_tier.rs:34-45,65-83`); handles `Rc<dyn DynPipe>` and `Arc<dyn SendDynPipe>` (`alloc_tier.rs:51,83`); `PipeHandle` fixes `In/Out` to `Request<Bytes>`/`Response<Bytes>` (`pipe/handler.rs:110`) | `BoxService`, `BoxCloneService` family (`tower-0.5.3/src/util/boxed/sync.rs:48`, `util/boxed_clone.rs`) |
| middleware composition | no `Layer` trait: `grep -rn 'trait Layer' proxima-primitives/src proxima-patterns/src` finds none. Wrappers are structs generic over `Inner` (`Retry<Inner, Clk>` `proxima-primitives/src/pipe/retry.rs:135`, `RateLimit<Inner, ..>` `proxima-primitives/src/pipe/rate_limit.rs:113`); `AndThen<First, Second>` (`proxima-primitives/src/pipe/primitives.rs:190`) and fluent `PipeExt::{and_then, filter, fanout, fanin}` (`proxima-primitives/src/pipe/ext.rs:45-80`); config-driven stack order set by `apply_middleware_stack` (`src/load.rs:1078-1100`) | `Layer<S> { fn layer(&self, inner: S) -> Self::Service }` (`tower-layer-0.3.3/src/lib.rs:95-100`), `ServiceBuilder` (`tower-0.5.3/src/builder/mod.rs:106`) |
| retries | `Retry<Inner, Clk>` with rules, attempts, delays, optional `RetryBudget` (`pipe/retry.rs:67,135-144`); sans-IO core `resilience::Retry` (`proxima-primitives/src/pipe/resilience/retry_exec.rs:22`), `backoff.rs`, `circuit_breaker.rs` | `retry::Retry<P, S>` with `Policy<Req, Res, E>` (`tower-0.5.3/src/retry/mod.rs:42`, `tower-0.5.3/src/retry/policy.rs:46`), feature `retry` |
| timeouts | no `Timeout` wrapper pipe: `grep -rnE 'struct (Timeout)' proxima-primitives/src proxima-patterns/src` finds none. Pieces: `proxima_core::time::timeout` (`proxima-core/src/time/mod.rs:178`) used inline by clients (`proxima-http/src/http1/client.rs:993`), and `Deadline` (`proxima-primitives/src/pipe/resilience/deadline.rs:7`) | `timeout::Timeout<T>` (`tower-0.5.3/src/timeout/mod.rs:19`), feature `timeout` |
| rate limit | `RateLimit<Inner, Extractor, Clk>`, keyed token buckets, bounded key map, caller drives `sweep_idle` (`proxima-primitives/src/pipe/rate_limit.rs:106-113`) | `limit::RateLimit<T>` with `Rate` (`tower-0.5.3/src/limit/rate/service.rs:13`, `tower-0.5.3/src/limit/rate/rate.rs:5`); plus `ConcurrencyLimit<T>` (`tower-0.5.3/src/limit/concurrency/service.rs:14`) |
| load balance | `Selection` trait with `RoundRobin`, `WeightedRoundRobin`, `LeastConn`, `WeightedLeastConn`, `Fallthrough`, over `UpstreamRef` with outlier policy (`proxima-patterns/src/balancer/selection.rs:94,111,230,279,345,395`; `upstream_ref.rs:74,98`). Power-of-two-choices: absent, `grep -rniE 'p2c\|power_of_two' proxima-patterns/src` finds nothing | `balance::p2c::Balance<D, Req>` over a `Discover` stream (`tower-0.5.3/src/balance/p2c/service.rs:28`) |
| buffer | no mpsc-backed `Buffer` service: `grep -rnE 'struct Buffer' proxima-primitives/src` finds none. `CreditGate` and `BoundedQueue` cover admission, not a worker-task handoff | `buffer::Buffer<Req, F>`, worker task plus channel (`tower-0.5.3/src/buffer/service.rs:19`) |
| no_std | `proxima-primitives` is `no_std` unless `std` is on; pipe forms need no allocator, combinators need `alloc` (`proxima-primitives/src/lib.rs:33-38`); `resilience` is no_std and no-alloc (`proxima-primitives/src/pipe/resilience/mod.rs:1-5`); `proxima-patterns` balancer needs `std` (`balancer/mod.rs:6-10`) | std only: `grep -n 'no_std' tower-0.5.3/src/lib.rs` finds nothing; `BoxError` is `Box<dyn std::error::Error + Send + Sync>` (`tower-0.5.3/src/lib.rs:228`) |
| runtime coupling | none in the trait; `Retry` and `RateLimit` take an injected `Clock` (`proxima-primitives/src/pipe/retry.rs:128-135`, `proxima-primitives/src/pipe/rate_limit.rs:113`) | `buffer`, `limit`, `load` and `make` pull tokio (`tower-0.5.3/Cargo.toml:63-69`, `:104-110`, `:111-115`, `:118-121`); `balance` includes `load` and `make` (`:55-62`) |

## Measured

No number on this page comes from an old run. One bench in the tree has tower
arms: `proxima-primitives/benches/pipe_vs_tower_dispatch.rs`. Its rows are
listed below with the numbers from one run of the command under Run it,
at commit 930bb0fcb18. The two older dispatch benches have no tower arm, so
their incumbent cell is `no arm`. Lower is better in every row (time per call).
Each arm cite is the `file:line` of the arm.

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `pipe_vs_tower_chain` x1, x4, x16: `Increment` stages joined by `PipeExt::and_then` / `ServiceBuilder` `map_request` layers over `service_fn`, driven as `ready().await?.call(..)` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:407-461`) (In the chain rows tower's 15 `map_request` stages are synchronous closures over one async terminal (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:193-237`) while proxima's `Increment` stages are each an async Pipe (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:74-84`), so the x16 ratio measures async-stage composition against sync closures; a sync proxima map arm is queued as its own bench card.) | 1.4496 ns / 9.5782 ns / 34.833 ns | 2.0685 ns / 2.0722 ns / 2.0707 ns | 0.70 / 4.62 / 16.82 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| same chains, tower driven with `poll_ready` skipped (`call_only`, tower's best case) (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:428-434`) (In the chain rows tower's 15 `map_request` stages are synchronous closures over one async terminal (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:193-237`) while proxima's `Increment` stages are each an async Pipe (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:74-84`), so the x16 ratio measures async-stage composition against sync closures; a sync proxima map arm is queued as its own bench card.) | 1.4496 ns / 9.5782 ns / 34.833 ns | 1.4495 ns / 1.4501 ns / 1.4493 ns | 1.00 / 6.61 / 24.03 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `pipe_vs_tower_stack_timeout_map_request`: bench-local `Deadline` over `Increment.and_then(Passthrough)` / `ServiceBuilder::new().timeout(..).map_request(..)` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:464-482`) | 19.506 ns | 38.360 ns | 0.51 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `pipe_vs_tower_error_path` x4: three increments then a stage that returns `Err` / the same on `ServiceBuilder`, both in `bench_error_path` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:1029-1047`) | 9.1744 ns | 1.8648 ns | 4.92 | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `SendPipe::call` through `noop_mw_x{depth}` middleware, depths 0, 1, 3, 5, 10 (`benches/substrate_dispatch.rs:104,106,107`) / no tower arm | 229.12 ns / 286.00 ns / 407.96 ns / 544.61 ns / 899.81 ns | no arm | n/a | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| same 3-deep chain at concurrency 1, 4, 16, 64 (`benches/substrate_dispatch.rs:131,132,134`) / no tower arm | 5.7942 µs / 8.2452 µs / 14.645 µs / 31.792 µs | no arm | n/a | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `request_path/synth_only` (`benches/request_path.rs:45`) / no tower arm | 237.04 ns | no arm | n/a | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `request_path/cache_hit` (`benches/request_path.rs:92`) / no tower arm | 1.4715 µs | no arm | n/a | lower | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |

`pipe_vs_tower_dispatch` runs on one tokio current-thread runtime with the time
driver on both sides (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:400-405`)
and keeps every future a stack value, so it compares static dispatch, not boxed
dispatch. It installs a counting global allocator and prints allocations over
10,000 calls per arm before timing
(`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:65-69,368-396`). The
proxima timeout is a bench-local `Deadline` pipe over
`proxima_core::time::timeout`, because the crate ships no `Timeout` pipe
(`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:122-145`). Neither timer
is armed when the inner future is ready on first poll, so that row times the
first-poll check, not timer firing.

`substrate_dispatch` runs on a multi-thread tokio runtime with 4 workers
(`benches/substrate_dispatch.rs:31`) and drives the chain through the JSON
loader and `PipeHandle`, so it times dynamic dispatch. The `grep -rniE 'tower'
benches/ proxima-http/benches/` over those two bench directories matches one
comment, `benches/h2_runtime_swap.rs:61`, about hyper's `service_fn`; no tower
arm there.

## Run it

| target | command | required-features |
|---|---|---|
| `pipe_vs_tower_dispatch` | `cargo bench -p proxima-primitives --bench pipe_vs_tower_dispatch` | `proxima-primitives/Cargo.toml:259-262` (`std`) |
| `substrate_dispatch` | `cargo bench --bench substrate_dispatch --features tokio` | `./Cargo.toml:1298` |
| `request_path` | `cargo bench --bench request_path --features tokio` | `./Cargo.toml:1279` |

## Gaps

| missing | closes it |
|---|---|
| boxed against boxed: `pipe_vs_tower_dispatch` is static dispatch on both sides; `BoxService` has no arm against `DynPipe` / `PipeHandle` | add an arm that boxes both stacks, so the comparison also holds where `substrate_dispatch` measures proxima today (JSON loader, `PipeHandle`, boxed `SendDynPipe`) |
| chain depths and runtimes differ: the tower bench uses x1, x4, x16 on a current-thread runtime; `substrate_dispatch` uses depths 0, 1, 3, 5, 10 on 4 workers | the numbers of the two benches are not comparable to each other; read the tower rows only against the other arm in the same group |
| `poll_ready` vs `Demand` / `CreditGate` cost | the tower side has `ready_call` and `call_only` arms, but the proxima side has no gate arm; add a `Demand` or `CreditGate` stage to the proxima chain |
| timer firing: the timeout row never arms a timer | an arm whose inner future is pending on first poll, so both timers register |
| the tower rows come from one run at one commit | repeat the command above before reading a ratio as more than direction |

## Where the designs differ

| axis | proxima | tower |
|---|---|---|
| state sharing | `&self` call, interior mutability, one value shared across callers (`proxima-primitives/src/pipe/primitives.rs:101`) | `&mut self` call, clone the service per caller |
| backpressure | explicit gate pipes composed in series: `Demand::new(BoundedPipe(inner), gate)` (`demand.rs:8-10`) | built into every `Service` via `poll_ready` |
| send-ness | two standalone traits, `Pipe` and `SendPipe`, because stable Rust cannot bound an RPITIT future in a subtrait (`proxima-primitives/src/pipe/primitives.rs:104-113`); the cost is a duplicated contract per tier | caller-side bounds on one trait |
| layering | wrapper structs and fluent sugar, no layer abstraction; order fixed by a loader (`src/load.rs:1075-1100`) | `Layer` and `ServiceBuilder` decouple wrapper from inner |
| tiers | pipe forms with no allocator up to `std` registries (`proxima-primitives/src/lib.rs:33-38`) | std and tokio |
