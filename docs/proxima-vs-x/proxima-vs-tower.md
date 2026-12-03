# proxima vs tower

Counterpart: the `Pipe` trait in proxima-primitives (`In -> Result<Out, Err>`,
async) and the combinators and patterns built on it in proxima-primitives and
proxima-patterns. Incumbent: tower 0.5.3, `tower-service` 0.3.3, `tower-layer`
0.3.3, read from `<cargo registry src>/index.crates.io-1949cf8c6b5b557f/`
(a 0.5.2 copy is also there; 0.5.3 is the one in `Cargo.lock:7025-7026`).

tower is not a direct dependency of any proxima manifest. It is in
`Cargo.lock` only transitively, through `axum` (`Cargo.lock:462`) and `tonic`
(`Cargo.lock:7007`). `grep -rn '^tower' --include=Cargo.toml .` over the
workspace (excluding `.wt/`, `target/`) finds no manifest entry.

## Answer table

| question | proxima | tower 0.5.3 |
|---|---|---|
| is proxima faster than tower | not measured: no bench has a tower arm (Measured). Gaps names the arm that closes it | tower 0.5.3 |
| do I get `poll_ready` backpressure | no. proxima has no `poll_ready`; backpressure is separate gate pipes, `Demand`, `CreditGate`, `BoundedQueue` (row below) | yes, part of `Service`, `tower-service-0.3.3/src/lib.rs:340` |
| do I get `Layer`, `Timeout`, `Buffer`, p2c balancer | no `Layer` trait, no `Timeout` pipe, no `Buffer` service, no p2c balancer in proxima (greps in the rows below) | yes: `tower-layer-0.3.3/src/lib.rs:95`, `tower-0.5.3/src/timeout/mod.rs:19`, `tower-0.5.3/src/buffer/service.rs:19`, `tower-0.5.3/src/balance/p2c/service.rs:28` |
| core trait | `trait Pipe { type In; type Out; type Err: Debug + 'static; fn call(&self, input: In) -> impl Future<Output = Result<Out, Err>>; }` (`proxima-primitives/src/pipe/primitives.rs:91-101`) | `trait Service<Request> { type Response; type Error; type Future: Future<Output = Result<Response, Error>>; fn poll_ready(&mut self, cx) -> Poll<Result<(), Error>>; fn call(&mut self, req) -> Future; }` (`tower-service-0.3.3/src/lib.rs:311-355`) |
| receiver | `&self`: a pipe is shared, state is interior (`proxima-primitives/src/pipe/primitives.rs:101`) | `&mut self`: one caller at a time, clone to share (`tower-service-0.3.3/src/lib.rs:340,355`) |
| request type | associated type `In`, so one impl per pipe | trait generic `Service<Request>`, so one type can serve several request types |
| future type | return-position `impl Future`, no `Box` needed | associated `Future` type, often `Pin<Box<dyn Future>>` (`tower-service-0.3.3/src/lib.rs:57`) |
| cross-thread form | separate `SendPipe` whose pipe and future are `Send` (`proxima-primitives/src/pipe/primitives.rs:114-123`); standalone because RPITIT `Send` cannot be added by a subtrait on stable (`proxima-primitives/src/pipe/primitives.rs:103-112`) | `Send` is a bound the caller writes at the use site |
| readiness and backpressure | no `poll_ready`. `Cargo.toml:1587-1588` calls the gate pattern "proxima's answer to tower's poll_ready": `Demand` is a dormancy gate checked synchronously at `call` entry (`proxima-primitives/src/pipe/demand.rs:1-12,25`), `CreditGate` awaits weighted capacity and holds it through the inner call (`credit_gate.rs:30-33`), `BoundedQueue` has a `FailMode` overflow policy (`proxima-primitives/src/pipe/bounded.rs:5-16`) | `poll_ready` is part of the trait; callers must see `Ready` before `call` (`tower-service-0.3.3/src/lib.rs:340`) |
| boxing | erased only on demand: `DynPipe` / `SendDynPipe` box the future and pin the error to `ProximaError` (`alloc_tier.rs:34-45,65-83`); handles `Rc<dyn DynPipe>` and `Arc<dyn SendDynPipe>` (`alloc_tier.rs:51,83`); `PipeHandle` fixes `In/Out` to `Request<Bytes>`/`Response<Bytes>` (`pipe/handler.rs:110`) | `BoxService`, `BoxCloneService` family (`tower-0.5.3/src/util/boxed/sync.rs:48`, `util/boxed_clone.rs`) |
| middleware composition | no `Layer` trait: `grep -rn 'trait Layer' proxima-primitives/src proxima-patterns/src` finds none. Wrappers are structs generic over `Inner` (`Retry<Inner, Clk>` `proxima-primitives/src/pipe/retry.rs:135`, `RateLimit<Inner, ..>` `proxima-primitives/src/pipe/rate_limit.rs:113`); `AndThen<First, Second>` (`proxima-primitives/src/pipe/primitives.rs:190`) and fluent `PipeExt::{and_then, filter, fanout, fanin}` (`proxima-primitives/src/pipe/ext.rs:45-80`); config-driven stack order set by `apply_middleware_stack` (`src/load.rs:1078-1100`) | `Layer<S> { fn layer(&self, inner: S) -> Self::Service }` (`tower-layer-0.3.3/src/lib.rs:95-100`), `ServiceBuilder` (`tower-0.5.3/src/builder/mod.rs:106`) |
| retries | `Retry<Inner, Clk>` with rules, attempts, delays, optional `RetryBudget` (`pipe/retry.rs:67,135-144`); sans-IO core `resilience::Retry` (`proxima-primitives/src/pipe/resilience/retry_exec.rs:22`), `backoff.rs`, `circuit_breaker.rs` | `retry::Retry<P, S>` with `Policy<Req, Res, E>` (`tower-0.5.3/src/retry/mod.rs:42`, `tower-0.5.3/src/retry/policy.rs:46`), feature `retry` |
| timeouts | no `Timeout` wrapper pipe: `grep -rnE 'struct (Timeout)' proxima-primitives/src proxima-patterns/src` finds none. Pieces: `proxima_core::time::timeout` (`proxima-core/src/time/mod.rs:131`) used inline by clients (`proxima-http/src/http1/client.rs:991`), and `Deadline` (`proxima-primitives/src/pipe/resilience/deadline.rs:7`) | `timeout::Timeout<T>` (`tower-0.5.3/src/timeout/mod.rs:19`), feature `timeout` |
| rate limit | `RateLimit<Inner, Extractor, Clk>`, keyed token buckets, bounded key map, caller drives `sweep_idle` (`proxima-primitives/src/pipe/rate_limit.rs:106-113`) | `limit::RateLimit<T>` with `Rate` (`tower-0.5.3/src/limit/rate/service.rs:13`, `tower-0.5.3/src/limit/rate/rate.rs:5`); plus `ConcurrencyLimit<T>` (`tower-0.5.3/src/limit/concurrency/service.rs:14`) |
| load balance | `Selection` trait with `RoundRobin`, `WeightedRoundRobin`, `LeastConn`, `WeightedLeastConn`, `Fallthrough`, over `UpstreamRef` with outlier policy (`proxima-patterns/src/balancer/selection.rs:94,111,230,279,345,395`; `upstream_ref.rs:74,98`). Power-of-two-choices: absent, `grep -rniE 'p2c\|power_of_two' proxima-patterns/src` finds nothing | `balance::p2c::Balance<D, Req>` over a `Discover` stream (`tower-0.5.3/src/balance/p2c/service.rs:28`) |
| buffer | no mpsc-backed `Buffer` service: `grep -rnE 'struct Buffer' proxima-primitives/src` finds none. `CreditGate` and `BoundedQueue` cover admission, not a worker-task handoff | `buffer::Buffer<Req, F>`, worker task plus channel (`tower-0.5.3/src/buffer/service.rs:19`) |
| no_std | `proxima-primitives` is `no_std` unless `std` is on; pipe forms need no allocator, combinators need `alloc` (`proxima-primitives/src/lib.rs:33-38`); `resilience` is no_std and no-alloc (`proxima-primitives/src/pipe/resilience/mod.rs:1-5`); `proxima-patterns` balancer needs `std` (`balancer/mod.rs:6-10`) | std only: `grep -n 'no_std' tower-0.5.3/src/lib.rs` finds nothing; `BoxError` is `Box<dyn std::error::Error + Send + Sync>` (`tower-0.5.3/src/lib.rs:228`) |
| runtime coupling | none in the trait; `Retry` and `RateLimit` take an injected `Clock` (`proxima-primitives/src/pipe/retry.rs:128-135`, `proxima-primitives/src/pipe/rate_limit.rs:113`) | `buffer`, `limit`, `load` and `make` pull tokio (`tower-0.5.3/Cargo.toml:63-69`, `:104-110`, `:111-115`, `:118-121`); `balance` includes `load` and `make` (`:55-62`) |

## Measured

No number on this page comes from an old run. No bench in the tree has a tower
arm, so no row compares proxima to tower: every incumbent cell is `no arm`.
The rows are the proxima-only dispatch arms that exist today. Every cell is
`rerun pending` until the commands under Run it are run at a known commit.
Lower is better in every row (time per call). Each arm cite is the `file:line`
of the arm.

| arm (proxima / incumbent) | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `SendPipe::call` through `noop_mw_x{depth}` middleware, depths 0, 1, 3, 5, 10 (`benches/substrate_dispatch.rs:104,106,107`) / no tower arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| same 3-deep chain at concurrency 1, 4, 16, 64 (`substrate_dispatch.rs:131,132,134`) / no tower arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `request_path/synth_only` (`benches/request_path.rs:45`) / no tower arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| `request_path/cache_hit` (`benches/request_path.rs:92`) / no tower arm | rerun pending | no arm | n/a | lower | rerun pending | rerun pending | rerun pending | rerun pending |

`substrate_dispatch` runs on a multi-thread tokio runtime with 4 workers
(`substrate_dispatch.rs:31`) and drives the chain through the JSON loader and
`PipeHandle`, so it times dynamic dispatch. The `grep -rniE 'tower' benches/
proxima-http/benches/` over the bench directories matches one comment,
`benches/h2_runtime_swap.rs:61`, about hyper's `service_fn`; no tower arm.

## Run it

| target | command | required-features |
|---|---|---|
| `substrate_dispatch` | `cargo bench --bench substrate_dispatch --features tokio` | `Cargo.toml:1292` |
| `request_path` | `cargo bench --bench request_path --features tokio` | `Cargo.toml:1273` |

No tower comparison command exists.

## Gaps

| missing | closes it |
|---|---|
| no tower arm in any bench | new `benches/pipe_vs_tower_dispatch.rs`: the same N-deep no-op chain built as `tower::ServiceBuilder` layers over a `service_fn` and as `AndThen` / `PipeExt` stages over a `Pipe`, depths matching `substrate_dispatch.rs`; `tower` 0.5.3 as a dev-dependency |
| `substrate_dispatch` goes through the JSON loader and `PipeHandle` (boxed `SendDynPipe`), so it measures dynamic dispatch | add a static-dispatch arm (`AndThen<Noop, ...>`) so the tower comparison can be made boxed against boxed (`BoxService`) and static against static |
| `poll_ready` vs `Demand` / `CreditGate` cost | a bench with a ready-check on every call on both sides; none exists |

## Where the designs differ

| axis | proxima | tower |
|---|---|---|
| state sharing | `&self` call, interior mutability, one value shared across callers (`primitives.rs:101`) | `&mut self` call, clone the service per caller |
| backpressure | explicit gate pipes composed in series: `Demand::new(BoundedPipe(inner), gate)` (`demand.rs:8-10`) | built into every `Service` via `poll_ready` |
| send-ness | two standalone traits, `Pipe` and `SendPipe`, because stable Rust cannot bound an RPITIT future in a subtrait (`primitives.rs:103-112`); the cost is a duplicated contract per tier | caller-side bounds on one trait |
| layering | wrapper structs and fluent sugar, no layer abstraction; order fixed by a loader (`src/load.rs:1075-1100`) | `Layer` and `ServiceBuilder` decouple wrapper from inner |
| tiers | pipe forms with no allocator up to `std` registries (`proxima-primitives/src/lib.rs:33-38`) | std and tokio |
