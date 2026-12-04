//! pinned per-core worker. composes C1 (Inbox) + C2 (TimerWheel) +
//! C3 (Reactor) + C4 (LocalExecutor) into the runtime worker that owns
//! one OS thread and one logical core.
//!
//! the worker loop drains cross-core spawn requests from the inbox,
//! polls the local executor's ready tasks, advances the timer wheel,
//! and parks on the reactor when idle (block until I/O ready or next
//! timer deadline). `Shutdown` request breaks the loop cleanly.

#![cfg(all(
    feature = "runtime-prime-executor",
    feature = "runtime-prime-reactor",
    any(
        feature = "runtime-prime-inbox-alloc",
        feature = "runtime-prime-inbox-dynamic"
    ),
))]

use std::cell::{Cell, OnceCell, RefCell, UnsafeCell};
use std::future::Future;
use std::io;
use std::ops::{Deref, DerefMut};
use std::pin::Pin;
use std::ptr;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{self, Ordering};
use std::task::{Context, Poll};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(any(test, feature = "runtime-prime-virtual-clock"))]
use proxima_clock::coarse::TickCell;
#[cfg(any(test, feature = "runtime-prime-virtual-clock"))]
use proxima_clock::ticks::Ticks;
use proxima_core::ProximaError;
use proxima_runtime::{CoreId, SpawnError, SpawnRequest};
// `error!` only fires under the inverted worker (`prime-tokio-compat-inverted`);
// `warn!`'s non-inverted call site is unconditional wherever this file compiles.
#[cfg(feature = "prime-tokio-compat-inverted")]
use proxima_telemetry::error;
use proxima_telemetry::warn;

#[cfg(not(feature = "runtime-prime-inbox-dynamic"))]
use super::super::core::inbox as inbox_impl;
#[cfg(feature = "runtime-prime-inbox-dynamic")]
use super::super::core::inbox_dynamic as inbox_impl;
use super::super::core::inline_task::InlineTask;
use super::super::core::local_executor::LocalExecutor;
use super::super::core::sized;
use super::super::core::timer::{Clock, Tick, TimerKey, TimerWheel};
#[cfg(all(target_os = "linux", feature = "io-uring"))]
use super::io_uring::reactor::drain_cqes_if_initialized;
use super::reactor::{Reactor, Standard, WakeStrategy, Wakeup};
use inbox_impl::Producer;

/// initial / busy-period spin count on an empty inbox before the worker
/// commits to a `reactor.turn` syscall. tuned for the bench's burst pattern
/// (producer feeds 1 task at a time; worker drains 1 while producer is
/// mid-burst). a kevent syscall is ~1μs; 256 spin_loops is ~100-300ns on
/// M1 — spinning that long hides the syscall cost when work is arriving.
///
/// P12: traces to `prime-runtime.toml`'s `[reactor]` section
/// (`spin_before_park_busy`), env-overridable per target
/// (`PRIME_REACTOR_SPIN_BEFORE_PARK_BUSY`) — see `build.rs`. this const
/// re-exports the generated `sized` value under its original name so the
/// call sites below are unchanged.
const SPIN_BEFORE_PARK_BUSY: u32 = sized::REACTOR_SPIN_BEFORE_PARK_BUSY;
/// post-idle spin count. spin only catches CROSS-CORE inbox traffic; if
/// recent wakes haven't been driven by the inbox, spin is wasted CPU. set
/// to 0 — when persistent idle is detected (no inbox arrivals over
/// `IDLE_PARK_THRESHOLD` consecutive parks), drop the spin entirely. lifts
/// back to BUSY the instant an inbox push lands.
///
/// the h2_load_5way bench (all wakes come from the reactor — same-core
/// I/O readiness, NOT cross-core inbox) drove this tuning: 477μs → 37μs
/// once we stopped spinning on the wrong channel. See
/// `docs/runtime-prime/discipline.md` v9-f and
/// `docs/pipe-to-metal/discipline.md` `reactor-spin-park` for the re-proof.
/// P12: `prime-runtime.toml`'s `[reactor].spin_before_park_idle`
/// (`PRIME_REACTOR_SPIN_BEFORE_PARK_IDLE`).
const SPIN_BEFORE_PARK_IDLE: u32 = sized::REACTOR_SPIN_BEFORE_PARK_IDLE;
/// consecutive empty parks WITHOUT INBOX ARRIVALS before we decide
/// cross-core traffic is dead and drop to IDLE mode.
///
/// P12: `prime-runtime.toml`'s `[reactor].idle_park_threshold`
/// (`PRIME_REACTOR_IDLE_PARK_THRESHOLD`).
const IDLE_PARK_THRESHOLD: u32 = sized::REACTOR_IDLE_PARK_THRESHOLD;
/// consecutive busy task polls before the worker services timers and the reactor
/// without parking, so a self-waking task cannot starve them.
///
/// `prime-runtime.toml` `[reactor].event_interval`.
const EVENT_INTERVAL: u32 = sized::REACTOR_EVENT_INTERVAL;

thread_local! {
    /// set once at worker startup; tasks query this via `current_core()`.
    static CURRENT_CORE: Cell<Option<CoreId>> = const { Cell::new(None) };
    /// pointer to the worker thread's `LocalExecutor`. used by
    /// `spawn_on_current_core` (called from within a running task). null
    /// outside a worker.
    static CURRENT_EXECUTOR: Cell<*const LocalExecutor> = const { Cell::new(ptr::null()) };
    /// pointer to the worker thread's `RefCell<TimerWheel<StdClock>>`. used
    /// by `timer_at` futures to register themselves on poll.
    static CURRENT_TIMER: Cell<*const RefCell<TimerWheel<StdClock>>> = const {
        Cell::new(ptr::null())
    };
    /// raw pointer to the worker thread's `Reactor`. used by proxima's
    /// TcpListener / TcpStream poll methods to register their wakers. Null
    /// outside a proxima worker. Uses raw `*mut Reactor` (not RefCell) to
    /// avoid the runtime borrow-tracking branch on every WouldBlock; the
    /// reactor is single-thread-owned by construction so no dynamic check
    /// is needed.
    static CURRENT_REACTOR: Cell<*mut Reactor> = const {
        Cell::new(ptr::null_mut())
    };
    /// Set by OS I/O futures when a poll registers a reactor waker and
    /// returns `Pending`. The worker consumes this after `executor.tick()`
    /// so I/O-bound tasks can park on the reactor immediately instead of
    /// paying one extra outer-loop lap through the generic busy fast path.
    static REACTOR_PENDING_THIS_TICK: Cell<bool> = const { Cell::new(false) };
}

/// returns the CoreId of the calling thread, or None if not on a worker.
#[must_use]
pub fn current_core() -> Option<CoreId> {
    CURRENT_CORE.with(Cell::get)
}

/// spawn a `?Send` future on the current worker's local executor. panics if
/// called from outside a proxima worker thread.
pub fn spawn_on_current_core(future: Pin<Box<dyn Future<Output = ()> + 'static>>) {
    CURRENT_EXECUTOR.with(|cell| {
        let raw = cell.get();
        assert!(
            !raw.is_null(),
            "spawn_on_current_core: not on a proxima worker thread"
        );
        // SAFETY: the worker only clears CURRENT_EXECUTOR after the loop
        // exits. while a task is running on this thread, the executor is
        // alive on its stack frame.
        unsafe { (*raw).spawn_local_pin(future) };
    });
}

/// future that resolves once the current core's timer reaches `deadline`.
/// must be polled on a proxima worker thread; panics otherwise.
pub fn timer_at(deadline: Tick) -> TimerAtFuture {
    TimerAtFuture {
        deadline,
        key: None,
    }
}

/// convert an absolute wall-clock `deadline` into a [`TimerAtFuture`]
/// keyed on the CURRENT worker's own timer-wheel clock — the same
/// source [`current_tick`] and [`schedule_wake`] read (and, through
/// them, the `timer_driver` no_mangle export) — instead of a
/// separately-captured epoch. Closes the split where `PrimeRuntime`
/// used to hold its own `Instant` anchor, sampled at runtime
/// construction, independently of the worker's own clock, sampled at
/// worker-thread launch: two `Instant::now()` reads at two different
/// wall-clock moments, collapsed to one read of the wheel's own "now"
/// plus a single fresh `Instant::now()` for the real-time delta. Must
/// be called on a proxima worker thread; panics otherwise (same
/// contract as [`timer_at`]).
pub fn timer_at_deadline(deadline: Instant) -> TimerAtFuture {
    let now_tick = current_tick();
    let delay_millis = deadline
        .saturating_duration_since(Instant::now())
        .as_millis();
    let delay_ticks = Tick::try_from(delay_millis).unwrap_or(Tick::MAX);
    timer_at(now_tick.saturating_add(delay_ticks))
}

/// current tick (ms since shard launch) from the worker's timer wheel.
/// must be called on a proxima worker thread; panics otherwise. pairs
/// with [`timer_at`] so a caller can schedule a relative delay
/// (`timer_at(current_tick() + delay_ms)`).
#[must_use]
pub fn current_tick() -> Tick {
    CURRENT_TIMER.with(|cell| {
        let raw = cell.get();
        assert!(
            !raw.is_null(),
            "current_tick: not on a proxima worker thread"
        );
        // SAFETY: same as timer_at — the worker keeps the timer alive for
        // its whole lifetime while a task runs on this thread.
        let timer_ref = unsafe { &*raw };
        timer_ref.borrow().now()
    })
}

/// non-panicking [`current_tick`]: `None` when not on a proxima worker
/// thread. lets a mixed-runtime caller — e.g. a tokio-hosted client whose
/// binary links the prime-wheel timer — fall back to a wall clock instead
/// of aborting.
#[must_use]
pub fn current_tick_checked() -> Option<Tick> {
    CURRENT_TIMER.with(|cell| {
        let raw = cell.get();
        if raw.is_null() {
            None
        } else {
            // SAFETY: same as current_tick — the worker keeps the timer alive
            // for its whole lifetime while a task runs on this thread.
            let timer_ref = unsafe { &*raw };
            Some(timer_ref.borrow().now())
        }
    })
}

/// `true` when the calling thread is a proxima worker (its per-core timer
/// wheel is reachable). Lets the link-time timer driver route off-worker
/// callers to a wall-clock fallback instead of panicking.
#[must_use]
pub fn on_worker() -> bool {
    CURRENT_TIMER.with(|cell| !cell.get().is_null())
}

/// Borrow the calling worker's [`Reactor`] to register an externally-owned
/// fd (e.g. an AF_XDP socket) for readiness, returning `None` off a proxima
/// worker thread or during a nested borrow. This is the same
/// per-core reactor the built-in `TcpStream`/`UdpSocket` register with; it
/// exists so an out-of-crate fd source reuses the epoll registration instead
/// of inventing a new source kind. Same worker-affinity contract as those
/// types: poll only on the worker that produced the registration.
pub fn with_current_reactor<Return>(apply: impl FnOnce(&mut Reactor) -> Return) -> Option<Return> {
    let mut reactor = borrow_current_reactor()?;
    Some(apply(&mut reactor))
}

pub(crate) struct ReactorBorrow {
    raw: *mut Reactor,
}

pub(crate) fn borrow_current_reactor() -> Option<ReactorBorrow> {
    let raw = CURRENT_REACTOR.with(|cell| cell.replace(ptr::null_mut()));
    if raw.is_null() {
        None
    } else {
        Some(ReactorBorrow { raw })
    }
}

impl Deref for ReactorBorrow {
    type Target = Reactor;

    fn deref(&self) -> &Reactor {
        // safety: taking the thread-local pointer excludes recursive borrows until drop.
        unsafe { &*self.raw }
    }
}

impl DerefMut for ReactorBorrow {
    fn deref_mut(&mut self) -> &mut Reactor {
        // safety: this guard alone owns access to the worker's reactor.
        unsafe { &mut *self.raw }
    }
}

impl Drop for ReactorBorrow {
    fn drop(&mut self) {
        CURRENT_REACTOR.with(|cell| cell.set(self.raw));
    }
}

#[inline]
pub(crate) fn note_reactor_pending() {
    REACTOR_PENDING_THIS_TICK.with(|cell| cell.set(true));
}

#[inline]
fn take_reactor_pending_hint() -> bool {
    REACTOR_PENDING_THIS_TICK.with(|cell| {
        let pending = cell.get();
        cell.set(false);
        pending
    })
}

/// Register `waker` to fire at `deadline` on the calling worker's timer wheel.
/// The low-level primitive behind the `proxima_core::time` prime-wheel
/// `Driver`: `Driver::schedule_wake` routes here so
/// `proxima_core::time::Sleep` (Send, tiered) runs on prime's per-core wheel
/// instead of a cross-thread std timer.
pub fn schedule_wake(deadline: Tick, waker: core::task::Waker) {
    CURRENT_TIMER.with(|cell| {
        let raw = cell.get();
        assert!(
            !raw.is_null(),
            "schedule_wake: not on a proxima worker thread"
        );
        // SAFETY: same as current_tick — the worker keeps the timer alive while
        // a task runs on this thread.
        let timer_ref = unsafe { &*raw };
        timer_ref.borrow_mut().register(deadline, waker);
    });
}

pub struct TimerAtFuture {
    deadline: Tick,
    key: Option<TimerKey>,
}

impl Future for TimerAtFuture {
    type Output = ();
    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<()> {
        let this = self.get_mut();
        CURRENT_TIMER.with(|cell| {
            let raw = cell.get();
            assert!(!raw.is_null(), "timer_at: not on a proxima worker thread");
            // SAFETY: same as CURRENT_EXECUTOR — worker keeps the timer
            // alive for its whole lifetime.
            let timer_ref = unsafe { &*raw };
            let mut timer = timer_ref.borrow_mut();
            let now = timer.now();
            if now >= this.deadline {
                if let Some(key) = this.key.take() {
                    timer.cancel(key);
                }
                return Poll::Ready(());
            }
            // re-register on each poll — current_tick has moved.
            if let Some(key) = this.key.take() {
                timer.cancel(key);
            }
            let new_key = timer.register(this.deadline, context.waker().clone());
            this.key = Some(new_key);
            Poll::Pending
        })
    }
}

impl Drop for TimerAtFuture {
    fn drop(&mut self) {
        if let Some(key) = self.key.take() {
            CURRENT_TIMER.with(|cell| {
                let raw = cell.get();
                if !raw.is_null() {
                    // SAFETY: same justification as poll.
                    let timer_ref = unsafe { &*raw };
                    timer_ref.borrow_mut().cancel(key);
                }
            });
        }
    }
}

/// drop-guard that clears the thread-local pointers on worker exit.
struct CurrentGuards;
impl Drop for CurrentGuards {
    fn drop(&mut self) {
        CURRENT_CORE.with(|cell| cell.set(None));
        CURRENT_EXECUTOR.with(|cell| cell.set(ptr::null()));
        CURRENT_TIMER.with(|cell| cell.set(ptr::null()));
        CURRENT_REACTOR.with(|cell| cell.set(ptr::null_mut()));
    }
}

/// monotonic clock for the per-worker timer wheel. tick = milliseconds.
/// lives next to `CoreShard` because it depends on `std`.
///
/// `Real` reads `std::time::Instant` directly — unchanged production
/// numeric behaviour (P14). `Virtual` reads a shared [`TickCell`] a
/// caller advances directly via `TickCell::set`, with zero wall-clock
/// sleep — the SAME clock [`current_tick`]/[`schedule_wake`] read (and,
/// through them, the `timer_driver` no_mangle export), so mocking the
/// cell mocks every reader of prime's timers at once. Gated behind
/// `runtime-prime-virtual-clock` (default-off) so only an opted-in build
/// carries the variant — production sees only `Real`. An enum, not a
/// `dyn Clock`: both call sites in this file (`worker_main`'s
/// `TimerWheel<StdClock>` and the outer loop's own `clock` variable)
/// stay a single concrete type, so the thread-local `CURRENT_TIMER`
/// pointer's type never changes and production code pays nothing for
/// the test seam.
#[derive(Clone)]
enum StdClock {
    Real {
        epoch: Instant,
    },
    #[cfg(any(test, feature = "runtime-prime-virtual-clock"))]
    Virtual {
        cell: Arc<TickCell>,
    },
}

impl StdClock {
    fn real() -> Self {
        Self::Real {
            epoch: Instant::now(),
        }
    }

    #[cfg(any(test, feature = "runtime-prime-virtual-clock"))]
    fn virtual_from(cell: Arc<TickCell>) -> Self {
        Self::Virtual { cell }
    }
}

impl Clock for StdClock {
    fn now(&self) -> Tick {
        match self {
            Self::Real { epoch } => epoch.elapsed().as_millis() as Tick,
            #[cfg(any(test, feature = "runtime-prime-virtual-clock"))]
            Self::Virtual { cell } => cell.get().as_raw(),
        }
    }
}

/// handle to a running per-core worker. holds the sender side of the
/// cross-core inbox, the wakeup handle (to interrupt the worker's
/// `reactor.turn` when an inbox push arrives during idle), and the join
/// handle for the worker thread.
pub struct CoreShardHandle {
    pub(crate) producer: Producer<SpawnRequest<InlineTask>>,
    wakeup: Wakeup,
    /// the core this handle drives. used by teardown to detect a self-join
    /// (Drop running ON its own worker thread) and detach instead of
    /// deadlocking.
    core_id: CoreId,
    /// `Option` so `Drop` can `take` and `.join()` the handle.
    join: Option<JoinHandle<()>>,
}

impl CoreShardHandle {
    /// dispatch a `Send` future to this core for execution. Returns
    /// `SpawnError::InboxFull` if the lane is at capacity (caller should
    /// retry — the future is consumed on Err), or `SpawnError::Disconnected`
    /// if the worker has shut down. fires the wakeup so a parked worker
    /// wakes immediately (vs waiting out the reactor idle).
    pub fn dispatch_send(
        &self,
        future: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'static>>,
    ) -> Result<(), SpawnError> {
        // try_send_mpsc, not try_send: this handle lives behind
        // `Arc<dyn Runtime>` and producers from many threads concurrently
        // call dispatch_send. try_send is SPSC-only — using it across
        // threads would race on a single lane's head/tail (UB).
        // try_send_mpsc assigns each calling thread its own SPSC lane
        // (lazy, via the inbox's monotonic `used_lanes` counter and a
        // thread-local cache). single-thread callers pay ~5-10ns vs
        // try_send's direct store; multi-thread callers gain correctness.
        let request = SpawnRequest::Send(future);
        if let Err(send_err) = self.producer.try_send_mpsc(request) {
            return Err(map_inbox_error(&send_err));
        }
        self.wakeup.fire();
        Ok(())
    }

    /// typed-task fast path. wraps `F` in an `InlineTask` (inline byte
    /// buffer for small `F`, single `Box<F>` for oversized), then ships
    /// the inlined task across the inbox — skipping the per-spawn
    /// `Pin<Box<dyn Future>>` fat-pointer allocation that
    /// [`Self::dispatch_send`] requires. on arrival the worker pushes the
    /// `InlineTask` straight into its slab; polls dispatch through the
    /// per-`F` vtable, no `dyn Future` indirection.
    ///
    /// same back-pressure semantics as [`Self::dispatch_send`]: inbox-full
    /// returns `Err(SpawnError::InboxFull)` with the future consumed.
    pub fn dispatch_send_inline<F>(&self, future: F) -> Result<(), SpawnError>
    where
        F: core::future::Future<Output = ()> + Send + 'static,
    {
        let task = InlineTask::new(future);
        let request = SpawnRequest::SendInline(task);
        if let Err(send_err) = self.producer.try_send_mpsc(request) {
            return Err(map_inbox_error(&send_err));
        }
        self.wakeup.fire();
        Ok(())
    }

    /// dispatch a factory closure to this core. the closure runs on the
    /// target worker and produces the `?Send` future to spawn locally.
    pub fn dispatch_factory(
        &self,
        factory: Box<
            dyn FnOnce() -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + 'static>>
                + Send
                + 'static,
        >,
    ) -> Result<(), SpawnError> {
        let request = SpawnRequest::Factory(factory);
        if let Err(send_err) = self.producer.try_send_mpsc(request) {
            return Err(map_inbox_error(&send_err));
        }
        self.wakeup.fire();
        Ok(())
    }

    /// quiesce this core: stop accepting new inbox pushes from any
    /// thread (subsequent `dispatch_*` returns `SpawnError::Disconnected`
    /// via the inbox-level `SendError::Closed`). Already-in-flight work
    /// continues; the worker drains until empty. Idempotent.
    ///
    /// Pair with [`Self::shutdown_and_join`] for a clean two-phase
    /// shutdown: quiesce → drain in-flight → shutdown. The wakeup fire
    /// is included so a parked worker observes the close immediately.
    pub fn quiesce(&self) {
        self.producer.close();
        self.wakeup.fire();
    }

    /// signal shutdown and join the worker thread. returns `Ok` after the
    /// worker has finished processing in-flight work.
    ///
    /// uses `try_send` (the SPSC fast path on the initial Producer's
    /// lane 0) rather than `try_send_mpsc`: shutdown is single-threaded
    /// by definition (only one shutdown_and_join / Drop fires per
    /// handle), so the SPSC contract holds. Avoids the lane-exhaustion
    /// panic when small-num_lanes test/runtime configurations call
    /// shutdown from a thread that never dispatched anything.
    pub fn shutdown_and_join(mut self) -> Result<(), ProximaError> {
        let _ = self.producer.try_send(SpawnRequest::Shutdown);
        self.wakeup.fire();
        if let Some(handle) = self.join.take() {
            // self-join guard: if a task on THIS worker triggered the
            // shutdown, joining our own thread returns EDEADLK and panics.
            // detach instead — the worker exits on the Shutdown we just sent.
            if current_core() == Some(self.core_id) {
                std::mem::forget(handle);
            } else {
                handle
                    .join()
                    .map_err(|_| ProximaError::Body("core shard worker panicked".into()))?;
            }
        }
        Ok(())
    }
}

impl Drop for CoreShardHandle {
    fn drop(&mut self) {
        // single-threaded by definition: use try_send (lane 0). see
        // `shutdown_and_join` comment for rationale.
        let _ = self.producer.try_send(SpawnRequest::Shutdown);
        self.wakeup.fire();
        if let Some(handle) = self.join.take() {
            // self-join guard: when the last `Arc<PrimeRuntime>` ref is held
            // by a task on this worker (serve_http captures `self.clone()` in
            // every connection handler), Drop runs ON this worker thread.
            // `pthread_join(self)` returns EDEADLK and panics — the
            // "Resource deadlock avoided" crash that took :9091 down. detach
            // instead; the worker exits on the Shutdown we just sent.
            if current_core() == Some(self.core_id) {
                std::mem::forget(handle);
            } else {
                let _ = handle.join();
            }
        }
    }
}

/// launch a worker thread pinned (best-effort) to `affinity`. returns a
/// handle holding the cross-core producer and the join handle.
pub fn launch(
    core_id: CoreId,
    affinity: Option<core_affinity::CoreId>,
) -> Result<CoreShardHandle, ProximaError> {
    launch_with_lanes(
        core_id,
        affinity,
        sized::INBOX_CAPACITY,
        sized::INBOX_CAPACITY,
    )
}

/// optional per-worker setup hook. Runs once on the worker thread before
/// the executor loop starts; the returned value lives on the worker's
/// stack for the worker's lifetime. lets P2 compat mode park a
/// `tokio::runtime::EnterGuard` on the worker (handle re-entry for
/// `tokio::*` API calls) without leaking tokio types into this file.
///
/// the closure itself must be `Send` because it ships from the main
/// thread to the worker thread at launch. the returned token is NOT
/// required to be `Send` — it never leaves the worker thread —
/// which lets it hold `!Send` types like `tokio::runtime::EnterGuard`.
pub type WorkerSetup = Box<dyn FnOnce() -> Box<dyn std::any::Any> + Send>;

/// launch with explicit inbox sizing (num lanes + per-lane capacity).
pub fn launch_with_lanes(
    core_id: CoreId,
    affinity: Option<core_affinity::CoreId>,
    num_lanes: usize,
    lane_capacity: usize,
) -> Result<CoreShardHandle, ProximaError> {
    launch_with_lanes_and_setup(core_id, affinity, num_lanes, lane_capacity, None)
}

/// launch_with_lanes + an optional `WorkerSetup`. The setup closure runs
/// once on the worker thread after thread-local context publication and
/// before the executor loop; its returned token is held on the worker
/// stack for the worker's lifetime.
pub fn launch_with_lanes_and_setup(
    core_id: CoreId,
    affinity: Option<core_affinity::CoreId>,
    num_lanes: usize,
    lane_capacity: usize,
    setup: Option<WorkerSetup>,
) -> Result<CoreShardHandle, ProximaError> {
    launch_with_clock(
        core_id,
        affinity,
        num_lanes,
        lane_capacity,
        setup,
        StdClock::real(),
    )
}

/// launches a worker whose timer wheel reads `cell` instead of
/// `Instant::now()`, so a caller can advance virtual time directly
/// (`cell.set(...)`) with zero wall-clock sleep. Gated behind
/// `runtime-prime-virtual-clock` (also reachable from prime's own
/// `#[cfg(test)]` builds) so a downstream crate's regression tests can
/// drive a real prime shard's timers deterministically — see
/// `proxima`'s `tests/units/virtual_time.rs` for a cross-crate proof.
/// Every production launcher (`launch`, `launch_with_lanes`,
/// `launch_with_lanes_and_setup`) always passes `StdClock::real` —
/// this function touches no production code path.
#[cfg(any(test, feature = "runtime-prime-virtual-clock"))]
pub fn launch_with_virtual_clock(
    core_id: CoreId,
    affinity: Option<core_affinity::CoreId>,
    num_lanes: usize,
    lane_capacity: usize,
    cell: Arc<TickCell>,
) -> Result<CoreShardHandle, ProximaError> {
    launch_with_clock(
        core_id,
        affinity,
        num_lanes,
        lane_capacity,
        None,
        StdClock::virtual_from(cell),
    )
}

fn launch_with_clock(
    core_id: CoreId,
    affinity: Option<core_affinity::CoreId>,
    num_lanes: usize,
    lane_capacity: usize,
    setup: Option<WorkerSetup>,
    clock: StdClock,
) -> Result<CoreShardHandle, ProximaError> {
    let (producer, consumer) = new_inbox(num_lanes, lane_capacity);
    // build the reactor outside the worker so the wakeup handle is
    // available to the parent thread before launch returns.
    let reactor = Reactor::new()
        .map_err(|err| ProximaError::Config(format!("init proxima reactor: {err}")))?;
    let wakeup = reactor.wakeup();
    let join = thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .name(format!("proxima-core-{}", core_id.0))
        .spawn(move || worker_main(core_id, affinity, consumer, reactor, setup, clock))
        .map_err(|err| ProximaError::Config(format!("spawn proxima core worker: {err}")))?;
    Ok(CoreShardHandle {
        producer,
        wakeup,
        core_id,
        join: Some(join),
    })
}

/// Convert the inbox's typed `SendError` into the Runtime-trait-level
/// `SpawnError`. The future or factory wrapped in the `SendError` is
/// dropped here — the trait contract documents that the value is consumed
/// on `Err`. Callers that want to retry use [`spawn_on_core_blocking_with`].
fn map_inbox_error<T>(send_err: &inbox_impl::SendError<T>) -> SpawnError {
    match send_err {
        inbox_impl::SendError::Full(_) => SpawnError::InboxFull,
        inbox_impl::SendError::Disconnected(_) => SpawnError::Disconnected,
        // NoLanes is a permanent inbox-sizing error for this caller
        // thread — there is no "wait and retry" recovery. Map to
        // Disconnected so the trait surface signals "this lane is
        // unreachable from this thread, give up" rather than spinning.
        #[cfg(not(feature = "runtime-prime-inbox-dynamic"))]
        inbox_impl::SendError::NoLanes(_) => SpawnError::Disconnected,
        // dynamic inbox: Busy = at lane ceiling, transient. Map to InboxFull
        // (retryable backpressure) — the task is NEVER dropped.
        #[cfg(feature = "runtime-prime-inbox-dynamic")]
        inbox_impl::SendError::Busy(_) => SpawnError::InboxFull,
        // Closed = inbox quiesced via `CoreShardHandle::quiesce()`.
        // Semantically the same as Disconnected at the trait surface
        // (don't retry). Distinct from Full (transient) and
        // Disconnected (target gone); collapsed here because callers
        // (retry helpers) want the same outcome.
        inbox_impl::SendError::Closed(_) => SpawnError::Disconnected,
    }
}

struct WorkerParts {
    core_id: CoreId,
    affinity: Option<core_affinity::CoreId>,
    consumer: inbox_impl::Consumer<SpawnRequest<InlineTask>>,
    reactor: Reactor,
    setup: Option<WorkerSetup>,
    clock: StdClock,
}

fn worker_main(
    core_id: CoreId,
    affinity: Option<core_affinity::CoreId>,
    consumer: inbox_impl::Consumer<SpawnRequest<InlineTask>>,
    reactor: Reactor,
    setup: Option<WorkerSetup>,
    clock: StdClock,
) {
    let parts = WorkerParts {
        core_id,
        affinity,
        consumer,
        reactor,
        setup,
        clock,
    };
    drive_worker::<Standard>(parts, |_| {}, || false);
}

/// Runs `root` with the CALLING thread as core `core`'s worker. This is the
/// worker loop of [`launch`] (inbox drain, `LocalExecutor::tick`, timer
/// advance, reactor park). It is not a foreign-thread park: no channel, no
/// second thread. Returns when `root` completes.
///
/// Setup allocations, counted: the reactor and inbox, the root task box, and
/// the output `Rc`. Nothing allocates per tick.
///
/// # Errors
/// Returns [`ProximaError::Config`] when the reactor cannot be created or the
/// worker loop ends before `root` completes.
#[must_use = "the root future's output is the program's result"]
pub fn run_on_this_thread<Root>(core: CoreId, root: Root) -> Result<Root::Output, ProximaError>
where
    Root: Future + 'static,
    Root::Output: 'static,
{
    run_on_this_thread_as::<Standard, Root>(core, root)
}

/// [`run_on_this_thread`] with the reactor's wake strategy chosen at compile
/// time. Composes the same [`Reactor`], `Readiness` and worker loop; only the
/// `Reactor::turn_as` masks differ. Use it for a runtime whose readers must
/// wake on hangup with no data pending, such as child-process pipes, with
/// [`Hangup`](super::reactor::Hangup); the default runtime keeps
/// [`Standard`] so nothing else pays for it.
///
/// # Errors
/// As [`run_on_this_thread`].
#[must_use = "the root future's output is the program's result"]
pub fn run_on_this_thread_as<S, Root>(
    core: CoreId,
    root: Root,
) -> Result<Root::Output, ProximaError>
where
    S: WakeStrategy,
    Root: Future + 'static,
    Root::Output: 'static,
{
    // the producer stays alive so try_recv reports Empty, never Disconnected.
    let (producer, consumer) = new_inbox(1, sized::INBOX_CAPACITY);
    let reactor = Reactor::new()
        .map_err(|err| ProximaError::Config(format!("init proxima reactor: {err}")))?;
    let output: Rc<OnceCell<Root::Output>> = Rc::new(OnceCell::new());
    let output_for_root = Rc::clone(&output);
    let output_for_exit = Rc::clone(&output);
    let parts = WorkerParts {
        core_id: core,
        affinity: None,
        consumer,
        reactor,
        setup: None,
        clock: StdClock::real(),
    };
    drive_worker::<S>(
        parts,
        move |executor| {
            executor.spawn_local(async move {
                let _ = output_for_root.set(root.await);
            });
        },
        move || output_for_exit.get().is_some(),
    );
    drop(producer);
    Rc::try_unwrap(output)
        .ok()
        .and_then(OnceCell::into_inner)
        .ok_or_else(|| ProximaError::Config("root future did not complete".to_owned()))
}

fn new_inbox(
    num_lanes: usize,
    lane_capacity: usize,
) -> (
    Producer<SpawnRequest<InlineTask>>,
    inbox_impl::Consumer<SpawnRequest<InlineTask>>,
) {
    #[cfg(not(feature = "runtime-prime-inbox-dynamic"))]
    {
        inbox_impl::channel::<SpawnRequest<InlineTask>>(num_lanes, lane_capacity)
    }
    // dynamic inbox: num_lanes is the eager FLOOR; lanes grow lazily to the
    // ceiling on demand (no task loss), rings allocate per active producer.
    #[cfg(feature = "runtime-prime-inbox-dynamic")]
    {
        let config = inbox_impl::InboxDynamicConfig {
            floor: num_lanes.max(1),
            ceiling: 1024,
            release: inbox_impl::ReleasePolicy::Always,
            lane_capacity,
        };
        inbox_impl::channel::<SpawnRequest<InlineTask>>(&config)
    }
}

fn drive_worker<S: WakeStrategy>(
    parts: WorkerParts,
    seed: impl FnOnce(&LocalExecutor),
    until: impl Fn() -> bool,
) {
    let WorkerParts {
        core_id,
        affinity,
        consumer,
        reactor,
        setup,
        clock,
    } = parts;
    let guards = CurrentGuards;

    // setup token lives on the worker's stack for the worker's lifetime.
    // P2 compat mode uses this to hold a `tokio::runtime::EnterGuard`
    // that re-enters the per-core sister tokio runtime for `tokio::*`
    // API calls inside prime tasks. on None, no-op.
    let _setup_token: Option<Box<dyn std::any::Any>> = setup.map(|s| s());

    if let Some(target) = affinity {
        // core_affinity::set_for_current panics on Linux (via libc::CPU_SET)
        // when the CoreId exceeds the platform's CPU count. guard with a
        // validity check so callers can pass bogus ids for testing without
        // aborting (best-effort semantics).
        let valid = core_affinity::get_core_ids()
            .map(|ids| ids.iter().any(|cid| cid.id == target.id))
            .unwrap_or(false);
        if valid {
            let _ = core_affinity::set_for_current(target);
        }
    }
    CURRENT_CORE.with(|cell| cell.set(Some(core_id)));

    // hand a clone of the reactor's wakeup to the LocalExecutor so cross-
    // thread TaskWakers (e.g. results delivered by ProximaBackgroundPool
    // worker threads, oneshot channels signaled from outside the worker)
    // can break us out of `reactor.turn` after pushing into `remote_ready`.
    // without this, a parked worker with no I/O to wait on stays parked
    // forever — the h2_spawn_blocking/prime bench hang.
    let executor_wakeup = reactor.wakeup();
    let executor = LocalExecutor::with_remote_wake(Some(Arc::new(move || executor_wakeup.fire())));
    // `timer`'s wheel clones the SAME `clock` this loop reads below — one
    // source, not two independently-sampled `StdClock`s.
    let timer: RefCell<TimerWheel<StdClock>> = RefCell::new(TimerWheel::new(clock.clone()));
    // the scoped TLS guard excludes reentrant borrows while keeping the reactor pinned here.
    let reactor: UnsafeCell<Reactor> = UnsafeCell::new(reactor);

    // declare this thread as the executor's worker thread. wakers fired on
    // this thread now route to the local (no-atomics) queue; cross-thread
    // wakers fall back to the SegQueue.
    executor.arm();

    // publish pointers for tasks running on this thread.
    CURRENT_EXECUTOR.with(|cell| cell.set(&executor as *const _));
    CURRENT_TIMER.with(|cell| cell.set(&timer as *const _));
    CURRENT_REACTOR.with(|cell| cell.set(reactor.get()));
    // retire published pointers before owned reactors and their arbitrary wakers drop.
    let _guards = guards;
    seed(&executor);
    let mut busy_polls: u32 = 0;

    // tracks consecutive empty parks where NO inbox activity was observed.
    // the spin gate's only purpose is catching cross-core inbox pushes
    // before the reactor.turn syscall — so the relevant signal for "spin
    // is helpful" is "did we recently see inbox traffic?" not "did anything
    // happen?". for I/O-bound workloads (h2 traffic, every wake comes via
    // reactor.turn, no inbox traffic) the spin is wasted time.
    let mut empty_parks_since_inbox: u32 = 0;

    loop {
        let mut shutdown = false;
        let mut inbox_arrivals: u32 = 0;
        // 1. drain inbox.
        loop {
            match consumer.try_recv() {
                Ok(SpawnRequest::Send(future)) => {
                    executor.spawn_local_pin(future);
                    inbox_arrivals = inbox_arrivals.saturating_add(1);
                }
                Ok(SpawnRequest::SendInline(task)) => {
                    // eager-poll: tasks that complete on first poll
                    // (counter += 1, fire-and-forget logging, etc.)
                    // never touch the slab. see LocalExecutor doc for
                    // correctness notes.
                    executor.spawn_local_inline_eager(task);
                    inbox_arrivals = inbox_arrivals.saturating_add(1);
                }
                Ok(SpawnRequest::Factory(factory)) => {
                    let future = factory();
                    executor.spawn_local_pin(future);
                    inbox_arrivals = inbox_arrivals.saturating_add(1);
                }
                Ok(SpawnRequest::Shutdown) => {
                    shutdown = true;
                    break;
                }
                Err(inbox_impl::TryRecvError::Empty) => break,
                Err(inbox_impl::TryRecvError::Disconnected) => {
                    shutdown = true;
                    break;
                }
            }
        }
        if shutdown {
            break;
        }

        // 2. poll ready tasks.
        let polled = executor.tick_budget(EVENT_INTERVAL as usize);
        if until() {
            break;
        }

        if inbox_arrivals > 0 {
            // producer-driven workload (cross-core spawn). the spin gate
            // will be useful — reset to BUSY mode.
            empty_parks_since_inbox = 0;
        }

        // 3. fast path: executor had work — loop back without touching
        // the clock or timer wheel. timers are millisecond-precision;
        // discovering them on the NEXT idle iteration is fine. saves
        // one Instant::now() + RefCell borrow + advance scan per
        // busy iteration — measurable on I/O-bound workloads (h2 hot
        // path runs ~4-8 worker iterations per request).
        let reactor_pending_after_tick = take_reactor_pending_hint();
        if polled == 0 {
            busy_polls = 0;
        } else {
            busy_polls = busy_polls.saturating_add(u32::try_from(polled).unwrap_or(u32::MAX));
            if busy_polls >= EVENT_INTERVAL {
                busy_polls = 0;
                timer.borrow_mut().advance(clock.now());
                let turn_result =
                    with_current_reactor(|reactor| reactor.turn_as::<S>(Some(Duration::ZERO)));
                if let Some(Err(err)) = turn_result
                    && err.kind() != std::io::ErrorKind::Interrupted
                {
                    warn!(error = %err, "proxima reactor busy-interval turn failed");
                }
                continue;
            }
        }
        if polled > 0 && !reactor_pending_after_tick {
            continue;
        }
        #[cfg(feature = "runtime-prime-reactor-trace")]
        if reactor_pending_after_tick {
            crate::trace::record_after_tick();
        }

        // 4. executor was idle — drain io_uring completions first (linux +
        // io-uring feature). wakers fired here push tasks to the executor's
        // ready queue; the fast-path check below picks them up on the next
        // tick without going to the park section.
        #[cfg(all(target_os = "linux", feature = "io-uring"))]
        {
            match drain_cqes_if_initialized() {
                Ok(uring_fired) if uring_fired > 0 => continue,
                Ok(_) => {}
                Err(err) => warn!(error = %err, "io_uring drain failed"),
            }
        }

        // fetch clock and run timer.
        let now = clock.now();
        let fired = timer.borrow_mut().advance(now);
        #[cfg(feature = "runtime-prime-reactor-trace")]
        if reactor_pending_after_tick {
            crate::trace::record_timer_done();
        }

        // 5. if idle, spin-poll briefly before parking. parking is expensive
        // (a kevent/epoll_wait syscall pair, ~1μs+ round-trip); for burst
        // workloads where the producer feeds tasks one-at-a-time, parking
        // between each push burns more time than the work itself. spin a
        // few hundred no-op iterations checking the inbox before committing
        // to a real park.
        if fired == 0 {
            let mut got_work = false;
            #[cfg(feature = "runtime-prime-reactor-harvest-io")]
            let has_live_reactor_sources =
                with_current_reactor(|reactor| reactor.live_sources() > 0).unwrap_or(false);
            #[cfg(not(feature = "runtime-prime-reactor-harvest-io"))]
            let has_live_reactor_sources = false;

            let spin_iters = if has_live_reactor_sources {
                SPIN_BEFORE_PARK_IDLE
            } else if empty_parks_since_inbox < IDLE_PARK_THRESHOLD {
                SPIN_BEFORE_PARK_BUSY
            } else {
                SPIN_BEFORE_PARK_IDLE
            };
            for _ in 0..spin_iters {
                core::hint::spin_loop();
                match consumer.try_recv() {
                    Ok(req) => {
                        match req {
                            SpawnRequest::Send(future) => {
                                executor.spawn_local_pin(future);
                            }
                            SpawnRequest::SendInline(task) => {
                                executor.spawn_local_inline_eager(task);
                            }
                            SpawnRequest::Factory(factory) => {
                                let future = factory();
                                executor.spawn_local_pin(future);
                            }
                            SpawnRequest::Shutdown => {
                                shutdown = true;
                            }
                        }
                        got_work = true;
                        break;
                    }
                    Err(inbox_impl::TryRecvError::Empty) => {}
                    Err(inbox_impl::TryRecvError::Disconnected) => {
                        shutdown = true;
                        got_work = true;
                        break;
                    }
                }
            }
            #[cfg(feature = "runtime-prime-reactor-trace")]
            if reactor_pending_after_tick {
                crate::trace::record_spin_done();
            }
            if shutdown {
                break;
            }
            if got_work {
                // spin caught an inbox push — producer is active. reset.
                empty_parks_since_inbox = 0;
                continue;
            }

            // still nothing — park on the reactor. wakeup.fire from a
            // producer will interrupt us.
            empty_parks_since_inbox = empty_parks_since_inbox.saturating_add(1);
            let next_deadline = timer.borrow().next_deadline();

            // virtual-clock auto-advance: nothing runnable (fired == 0,
            // spin found no inbox work) and a timer IS pending — jump the
            // cell straight to that deadline instead of a real epoll/kevent
            // park. Same technique FoundationDB/madsim/turmoil use: 30
            // simulated seconds costs one seqlock store, not a real park.
            // Gated on `runtime-prime-virtual-clock` so the `Real`-clock
            // path (the `let timeout = ...` below, unchanged) is the only
            // code a production build ever sees. Quiescence with no
            // pending timer (`next_deadline` is `None`) falls through to
            // the genuine park below — there is nothing to advance to.
            #[cfg(any(test, feature = "runtime-prime-virtual-clock"))]
            if let (Some(deadline), StdClock::Virtual { cell }) = (next_deadline, &clock) {
                cell.set(Ticks::from_raw(deadline));
                continue;
            }

            let timeout = match next_deadline {
                Some(deadline) => {
                    let delta = deadline.saturating_sub(now);
                    Some(Duration::from_millis(delta))
                }
                None => None,
            };
            {
                with_current_reactor(|reactor| reactor.arm_wakeup());
                // Dekker-pattern fence (matches the one in
                // `Wakeup::fire`). arm_wakeup wrote `needs_wake` with
                // Release; the recheck below reads the inbox `tail`
                // with Acquire (via consumer.try_recv). Release/Acquire
                // on different atomics doesn't establish cross-variable
                // happens-before — without this SeqCst fence pair,
                // worker and producer can both observe stale loads:
                // worker sees empty inbox AND producer sees needs_wake
                // = false. Worker parks; task wedged. With the fence
                // pair (worker + Wakeup::fire) participating in the
                // SeqCst total order, whichever sequenced-first, the
                // other side observes its preceding store: producer
                // fires (worker arm visible) OR worker drains
                // (producer push visible).
                atomic::fence(Ordering::SeqCst);
                #[cfg(feature = "runtime-prime-reactor-trace")]
                if reactor_pending_after_tick {
                    crate::trace::record_arm_wakeup();
                }
                // race close: between the tick() at step 2 returning
                // polled=0 and `arm_wakeup` here, a producer may have
                // (a) pushed into the cross-core inbox AND called
                // `wakeup.fire()`, or (b) the cross-thread TaskWaker
                // pushed into `remote_ready` AND called the same
                // `wakeup.fire()`. In either case the fire was a
                // no-op because `needs_wake` was false. Without a
                // recheck, the work is lost and we park forever on
                // `turn`. After `arm_wakeup` every subsequent fire
                // WILL queue a kevent; the only remaining gap is the
                // work already landed before arm_wakeup ran. Drain
                // both surfaces — INBOX and executor ready queues
                // — before committing to a park.
                //
                // INBOX recheck is load-bearing: missing it deadlocked
                // W4 under contention (a single task never picked up
                // because its `try_send_mpsc` + `fire()` raced with
                // this worker's spin-loop end → arm_wakeup). Repro
                // pre-fix was `examples/w4_mutex_repro` — 100 iters,
                // hangs by ~iter 50 with `started per core = [1, 0,
                // 1, 1]` (one task wedged in the inbox).
                let mut inbox_drained: usize = 0;
                let mut inbox_shutdown = false;
                loop {
                    match consumer.try_recv() {
                        Ok(SpawnRequest::Send(future)) => {
                            executor.spawn_local_pin(future);
                            inbox_drained = inbox_drained.saturating_add(1);
                        }
                        Ok(SpawnRequest::SendInline(task)) => {
                            executor.spawn_local_inline_eager(task);
                            inbox_drained = inbox_drained.saturating_add(1);
                        }
                        Ok(SpawnRequest::Factory(factory)) => {
                            let future = factory();
                            executor.spawn_local_pin(future);
                            inbox_drained = inbox_drained.saturating_add(1);
                        }
                        Ok(SpawnRequest::Shutdown) => {
                            inbox_shutdown = true;
                            break;
                        }
                        Err(inbox_impl::TryRecvError::Empty) => break,
                        Err(inbox_impl::TryRecvError::Disconnected) => {
                            inbox_shutdown = true;
                            break;
                        }
                    }
                }
                if inbox_shutdown {
                    with_current_reactor(|reactor| reactor.disarm_wakeup());
                    break;
                }
                let recheck_polled = executor.tick_budget(EVENT_INTERVAL as usize);
                let recheck_fired = timer.borrow_mut().advance(clock.now());
                #[cfg(feature = "runtime-prime-reactor-trace")]
                if reactor_pending_after_tick {
                    crate::trace::record_recheck_done();
                }
                if inbox_drained + recheck_polled + recheck_fired > 0 {
                    #[cfg(feature = "runtime-prime-reactor-trace")]
                    if reactor_pending_after_tick {
                        crate::trace::record_recheck_continue(
                            inbox_drained,
                            recheck_polled,
                            recheck_fired,
                        );
                    }
                    with_current_reactor(|reactor| reactor.disarm_wakeup());
                    if inbox_drained > 0 {
                        empty_parks_since_inbox = 0;
                    }
                    continue;
                }
                #[cfg(feature = "runtime-prime-reactor-trace")]
                crate::trace::record_turn_enter();
                let turn_result = with_current_reactor(|reactor| reactor.turn_as::<S>(timeout))
                    .unwrap_or_else(|| Err(io::Error::other("worker reactor unavailable")));
                #[cfg(feature = "runtime-prime-reactor-trace")]
                crate::trace::record_turn_exit(turn_result.as_ref().map_or(0, |fired| *fired));
                if let Err(err) = turn_result
                    && err.kind() != std::io::ErrorKind::Interrupted
                {
                    warn!(error = %err, "proxima reactor turn failed");
                }
                with_current_reactor(|reactor| reactor.disarm_wakeup());
                // drain io_uring CQEs immediately after the epoll park so that
                // completions triggered by the ring-fd EPOLLIN wake are
                // processed before the next executor tick.
                #[cfg(all(target_os = "linux", feature = "io-uring"))]
                if let Err(err) = super::io_uring::reactor::drain_cqes_if_initialized() {
                    warn!(error = %err, "io_uring post-park drain failed");
                }
            }
        }
    }

    // retire TLS before arbitrary task destructors; retained socket cancellations
    // remain owned until the reactor tears down after the executor.
    drop(_guards);
    drop(executor);
}

/// Inverted-compat launch (design D2): like [`launch_with_lanes`], but the
/// worker thread runs [`worker_main_inverted`] — it OWNS a sister tokio
/// current-thread runtime on its own thread and ticks the prime executor
/// inside `sister.block_on(...)`, so raw `tokio::spawn` from a prime task
/// takes tokio's LOCAL fast path (no per-spawn driver.unpark/kevent).
///
/// gated on `prime-tokio-compat-inverted`. minimal park; full Dekker-park
/// fidelity tracked in discipline-inverted-compat.md.
#[cfg(feature = "prime-tokio-compat-inverted")]
pub fn launch_inverted(
    core_id: CoreId,
    affinity: Option<core_affinity::CoreId>,
) -> Result<CoreShardHandle, ProximaError> {
    launch_inverted_with_lanes(
        core_id,
        affinity,
        sized::INBOX_CAPACITY,
        sized::INBOX_CAPACITY,
    )
}

/// [`launch_inverted`] with explicit inbox sizing.
#[cfg(feature = "prime-tokio-compat-inverted")]
pub fn launch_inverted_with_lanes(
    core_id: CoreId,
    affinity: Option<core_affinity::CoreId>,
    num_lanes: usize,
    lane_capacity: usize,
) -> Result<CoreShardHandle, ProximaError> {
    #[cfg(not(feature = "runtime-prime-inbox-dynamic"))]
    let (producer, consumer) =
        inbox_impl::channel::<SpawnRequest<InlineTask>>(num_lanes, lane_capacity);
    #[cfg(feature = "runtime-prime-inbox-dynamic")]
    let (producer, consumer) = {
        let config = inbox_impl::InboxDynamicConfig {
            floor: num_lanes.max(1),
            ceiling: 1024,
            release: inbox_impl::ReleasePolicy::Always,
            lane_capacity,
        };
        inbox_impl::channel::<SpawnRequest<InlineTask>>(&config)
    };
    let reactor = Reactor::new()
        .map_err(|err| ProximaError::Config(format!("init proxima reactor: {err}")))?;
    let wakeup = reactor.wakeup();
    let join = thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .name(format!("proxima-core-inverted-{}", core_id.0))
        .spawn(move || worker_main_inverted(core_id, affinity, consumer, reactor))
        .map_err(|err| {
            ProximaError::Config(format!("spawn proxima inverted core worker: {err}"))
        })?;
    Ok(CoreShardHandle {
        producer,
        wakeup,
        core_id,
        join: Some(join),
    })
}

/// Inverted-compat worker (design D2). The worker thread OWNS a sister tokio
/// current-thread runtime (NOT a separate driver thread) and holds its
/// `EnterGuard` on the stack for its whole life, so `tokio::spawn` from a
/// prime task running here resolves to the sister. Each loop iteration ticks
/// the prime executor INSIDE `sister.block_on(...)` — that is the property
/// proven to make the prime-task `tokio::spawn` LOCAL (~95ns vs ~379ns
/// remote). A bounded `yield_now` per iteration lets sister-spawned tasks make
/// progress.
///
/// This is the minimal D2 proof: the park below is a short bounded
/// `reactor.turn` with the wakeup armed/disarmed each cycle and an inbox
/// recheck — it does NOT replicate `worker_main`'s full Dekker-fence wakeup
/// machinery. minimal park; full Dekker-park fidelity tracked in
/// discipline-inverted-compat.md.
#[cfg(feature = "prime-tokio-compat-inverted")]
fn worker_main_inverted(
    core_id: CoreId,
    affinity: Option<core_affinity::CoreId>,
    consumer: inbox_impl::Consumer<SpawnRequest<InlineTask>>,
    reactor: Reactor,
) {
    let guards = CurrentGuards;

    if let Some(target) = affinity {
        let valid = core_affinity::get_core_ids()
            .map(|ids| ids.iter().any(|cid| cid.id == target.id))
            .unwrap_or(false);
        if valid {
            let _ = core_affinity::set_for_current(target);
        }
    }
    CURRENT_CORE.with(|cell| cell.set(Some(core_id)));

    // the sister runtime is OWNED by this worker thread and never moves off
    // it. building it here (not on a separate driver thread) is the whole
    // point of D2: `block_on` runs ON this thread, so `tokio::spawn` issued
    // by code inside it is a LOCAL schedule.
    let sister = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .thread_name(format!("prime-inverted-sister-{}", core_id.0))
        .build()
    {
        Ok(value) => value,
        Err(err) => {
            error!(error = %err, core = core_id.0, "inverted sister runtime build failed");
            return;
        }
    };
    // EnterGuard is !Send — held on the worker stack, never moved across
    // threads. with it live, `tokio::runtime::Handle::current()` (and thus
    // `tokio::spawn`) from any prime task polled on this thread resolves to
    // the sister.
    let _enter = sister.handle().enter();

    // C2b (linux): register prime's epoll fd into the sister's reactor so the
    // idle park waits on ONE thing — the sister mio — yet still wakes on prime
    // readiness (prime I/O OR an inbox wakeup, both surfacing as prime's epoll
    // fd becoming readable). built inside the sister context (EnterGuard live)
    // so it registers with the sister's IO driver. the fd stays owned by
    // `reactor`; `InvertedWakeFd` does not close it. on non-linux the worker
    // falls back to the bounded sister/prime park below (C2a).
    #[cfg(target_os = "linux")]
    let wake_async = {
        let prime_poll_fd = reactor.raw_poll_fd();
        // SAFETY: prime_poll_fd is the epfd owned by `reactor`, open until the reactor drops;
        // `wake_async` is dropped explicitly before that at the end of this function.
        match unsafe {
            tokio::io::unix::AsyncFd::register_with_interest(
                InvertedWakeFd(prime_poll_fd),
                tokio::io::Interest::READABLE,
            )
        } {
            Ok(value) => value,
            Err(err) => {
                error!(error = %err, core = core_id.0, "inverted wake AsyncFd registration failed");
                return;
            }
        }
    };

    let executor_wakeup = reactor.wakeup();
    let executor = LocalExecutor::with_remote_wake(Some(Arc::new(move || executor_wakeup.fire())));
    let clock = StdClock::real();
    let timer: RefCell<TimerWheel<StdClock>> = RefCell::new(TimerWheel::new(clock.clone()));
    let reactor: UnsafeCell<Reactor> = UnsafeCell::new(reactor);

    executor.arm();

    CURRENT_EXECUTOR.with(|cell| cell.set(&executor as *const _));
    CURRENT_TIMER.with(|cell| cell.set(&timer as *const _));
    CURRENT_REACTOR.with(|cell| cell.set(reactor.get()));
    // retire published pointers before owned reactors and their arbitrary wakers drop.
    let _guards = guards;

    // sister spawned-task count from the previous idle check. used to tell a
    // draining tokio::spawn burst (count changing → keep driving) apart from
    // tasks parked on I/O/timers (count stable → fall to the bounded park).
    let mut prev_sister_alive: usize = 0;

    loop {
        let mut shutdown = false;
        // 1. drain inbox onto the local executor.
        loop {
            match consumer.try_recv() {
                Ok(SpawnRequest::Send(future)) => {
                    executor.spawn_local_pin(future);
                }
                Ok(SpawnRequest::SendInline(task)) => {
                    executor.spawn_local_inline_eager(task);
                }
                Ok(SpawnRequest::Factory(factory)) => {
                    let future = factory();
                    executor.spawn_local_pin(future);
                }
                Ok(SpawnRequest::Shutdown) => {
                    shutdown = true;
                    break;
                }
                Err(inbox_impl::TryRecvError::Empty) => break,
                Err(inbox_impl::TryRecvError::Disconnected) => {
                    shutdown = true;
                    break;
                }
            }
        }
        if shutdown {
            break;
        }

        // 2. tick the prime executor INSIDE sister.block_on. block_on does NOT
        // require a 'static future, so the async block can borrow `&executor`
        // off this stack frame. polling prime tasks here means any
        // `tokio::spawn` they issue lands on the sister LOCALLY (the D2
        // property). the bounded `yield_now` loop then lets those sister-
        // spawned tasks make progress without an unbounded drain.
        let polled = sister.block_on(async {
            let count = executor.tick();
            for _ in 0..SISTER_DRIVE_YIELDS {
                tokio::task::yield_now().await;
            }
            count
        });

        if polled > 0 {
            prev_sister_alive = sister.metrics().num_alive_tasks();
            continue;
        }

        // keep driving the sister while its spawned-task count is still
        // changing — that is a tokio::spawn burst actively draining, and a
        // park here would stall the ready tasks for the park timeout. when
        // the count is stable and non-zero the sister is waiting on I/O or
        // timers, so fall through to the bounded park (it is redriven within
        // INVERTED_PARK_TIMEOUT). count==0 means idle: park for real.
        let sister_alive = sister.metrics().num_alive_tasks();
        let draining = sister_alive != 0 && sister_alive != prev_sister_alive;
        prev_sister_alive = sister_alive;
        if draining {
            continue;
        }

        // count is stable and non-zero: the sister has tasks parked on I/O or
        // timers, not draining. on non-linux (C2a) drive the sister's OWN
        // reactor for a bounded slice (block_on parks on mio once its run queue
        // empties), so socket/timer readiness is serviced — a task that becomes
        // ready mid-slice runs at once; prime wakeups stall up to the bound
        // (cross-reactor). on linux the unified park below (C2b) handles this
        // case without the bounded poll.
        #[cfg(not(target_os = "linux"))]
        if sister_alive > 0 {
            sister.block_on(async {
                tokio::time::sleep(INVERTED_PARK_TIMEOUT).await;
            });
            continue;
        }

        // 3. advance the timer wheel.
        let now = clock.now();
        let fired = timer.borrow_mut().advance(now);
        if fired > 0 {
            continue;
        }

        // 4. minimal park: arm the wakeup, recheck the inbox (a producer may
        // have pushed + fired between the tick above and here), then a short
        // bounded reactor.turn. a producer's wakeup.fire interrupts it; the
        // bounded timeout caps how long a missed-wake costs. minimal park;
        // full Dekker-park fidelity tracked in discipline-inverted-compat.md.
        with_current_reactor(|reactor| reactor.arm_wakeup());
        atomic::fence(Ordering::SeqCst);
        let mut rearmed = false;
        loop {
            match consumer.try_recv() {
                Ok(SpawnRequest::Send(future)) => {
                    executor.spawn_local_pin(future);
                    rearmed = true;
                }
                Ok(SpawnRequest::SendInline(task)) => {
                    executor.spawn_local_inline_eager(task);
                    rearmed = true;
                }
                Ok(SpawnRequest::Factory(factory)) => {
                    let future = factory();
                    executor.spawn_local_pin(future);
                    rearmed = true;
                }
                Ok(SpawnRequest::Shutdown) => {
                    shutdown = true;
                    break;
                }
                Err(inbox_impl::TryRecvError::Empty) => break,
                Err(inbox_impl::TryRecvError::Disconnected) => {
                    shutdown = true;
                    break;
                }
            }
        }
        if shutdown {
            with_current_reactor(|reactor| reactor.disarm_wakeup());
            break;
        }
        if rearmed {
            with_current_reactor(|reactor| reactor.disarm_wakeup());
            continue;
        }
        // C2a (non-linux): bounded park on prime's reactor; a producer's
        // wakeup.fire interrupts it, the timeout caps a missed-wake stall.
        #[cfg(not(target_os = "linux"))]
        if let Some(Err(err)) =
            with_current_reactor(|reactor| reactor.turn(Some(INVERTED_PARK_TIMEOUT)))
            && err.kind() != std::io::ErrorKind::Interrupted
        {
            warn!(error = %err, "proxima inverted reactor turn failed");
        }
        // C2b (linux): unified park. wait on the sister's reactor (which
        // services tokio I/O + timers while parked) until prime's epoll fd is
        // readable — prime I/O OR an inbox wakeup eventfd write — then drain
        // prime's ready sources non-blocking. the fd bridge means prime wakeups
        // are instant (no bounded poll for them); the INVERTED_PARK_TIMEOUT
        // pacemaker only bounds sister-timer latency (see below).
        #[cfg(target_os = "linux")]
        {
            // bounded by INVERTED_PARK_TIMEOUT as a pacemaker: the readable()
            // wakes instantly on prime epoll-fd readiness (prime work), and the
            // timeout guarantees the sister time driver still turns at least
            // every INVERTED_PARK_TIMEOUT so a sister timer registered by
            // prime-task code fires (host-b caught this — an unbounded park
            // hung tokio::time::sleep awaited in a prime task).
            sister.block_on(async {
                if let Ok(Ok(mut guard)) =
                    tokio::time::timeout(INVERTED_PARK_TIMEOUT, wake_async.readable()).await
                {
                    guard.clear_ready();
                }
            });
            if let Some(Err(err)) =
                with_current_reactor(|reactor| reactor.turn(Some(std::time::Duration::ZERO)))
                && err.kind() != std::io::ErrorKind::Interrupted
            {
                warn!(error = %err, "proxima inverted reactor drain failed");
            }
        }
        with_current_reactor(|reactor| reactor.disarm_wakeup());
    }

    drop(_guards);
    drop(executor);
    // wake_async is declared before reactor; drop it now so it deregisters before reactor closes epfd.
    #[cfg(target_os = "linux")]
    drop(wake_async);
}

/// per-iteration bounded yields that let sister-spawned tokio tasks make
/// progress inside the worker's `block_on`. small fixed count — enough for a
/// burst of `tokio::spawn`ed leaf tasks to complete without an unbounded
/// drain that could starve the prime executor.
#[cfg(feature = "prime-tokio-compat-inverted")]
const SISTER_DRIVE_YIELDS: u32 = sized::COMPAT_SISTER_DRIVE_YIELDS;

/// park-timeout for the inverted worker. on non-linux (C2a) it bounds the
/// bounded poll. on linux (C2b) it is the pacemaker on the unified park: the
/// prime epoll-fd bridge wakes instantly on prime work, but a sister timer
/// registered by prime-task code does not set the sister mio park deadline, so
/// without a periodic turn the timer never fires. capping the park at this
/// timeout guarantees the sister time driver advances at least this often.
#[cfg(feature = "prime-tokio-compat-inverted")]
const INVERTED_PARK_TIMEOUT: Duration = Duration::from_millis(sized::COMPAT_PARK_TIMEOUT_MS);

/// non-owning wrapper so `tokio::io::unix::AsyncFd` can register prime's epoll
/// fd into the sister reactor (C2b unified park) without taking ownership — the
/// fd stays owned by prime's `Reactor`, so this must NOT close it on drop.
#[cfg(all(feature = "prime-tokio-compat-inverted", target_os = "linux"))]
struct InvertedWakeFd(std::os::fd::RawFd);

#[cfg(all(feature = "prime-tokio-compat-inverted", target_os = "linux"))]
impl std::os::fd::AsRawFd for InvertedWakeFd {
    fn as_raw_fd(&self) -> std::os::fd::RawFd {
        self.0
    }
}

/// Cancel the wake `schedule_wake` registered for `waker` at `deadline`. The
/// released waker is dropped after the wheel borrow ends: dropping it can drop
/// a task that holds another timer future, which borrows the wheel again.
pub fn cancel_wake(deadline: Tick, waker: &core::task::Waker) {
    let released = CURRENT_TIMER.with(|cell| {
        let raw = cell.get();
        if raw.is_null() {
            return None;
        }
        // SAFETY: same as schedule_wake.
        let timer_ref = unsafe { &*raw };
        timer_ref.borrow_mut().cancel_waker(deadline, waker)
    });
    drop(released);
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    #[cfg(unix)]
    use super::super::reactor::Hangup;
    #[cfg(unix)]
    use super::super::readiness::{Readiness, ReadyState};
    use super::*;
    #[cfg(unix)]
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    #[cfg(unix)]
    use std::pin::pin;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn launch_then_send_runs_the_future_on_the_worker() {
        let counter = Arc::new(AtomicUsize::new(0));
        let counter_for_future = counter.clone();
        let handle = launch_with_lanes(CoreId(0), None, 2, 16).expect("launch");
        handle
            .dispatch_send(Box::pin(async move {
                counter_for_future.fetch_add(1, Ordering::AcqRel);
            }))
            .expect("send");
        // poll until the worker observes our send. up to 1s.
        let deadline = Instant::now() + Duration::from_secs(1);
        while counter.load(Ordering::Acquire) == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(counter.load(Ordering::Acquire), 1);
        handle.shutdown_and_join().expect("shutdown");
    }

    #[test]
    fn factory_spawn_runs_local_future() {
        let counter = Arc::new(AtomicUsize::new(0));
        let counter_for_factory = counter.clone();
        let handle = launch_with_lanes(CoreId(1), None, 2, 16).expect("launch");
        handle
            .dispatch_factory(Box::new(move || {
                let counter = counter_for_factory.clone();
                Box::pin(async move {
                    counter.fetch_add(1, Ordering::AcqRel);
                })
            }))
            .expect("send");
        let deadline = Instant::now() + Duration::from_secs(1);
        while counter.load(Ordering::Acquire) == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(counter.load(Ordering::Acquire), 1);
        handle.shutdown_and_join().expect("shutdown");
    }

    #[test]
    fn shutdown_joins_cleanly() {
        let handle = launch_with_lanes(CoreId(2), None, 2, 16).expect("launch");
        handle.shutdown_and_join().expect("shutdown");
    }

    #[test]
    fn current_core_inside_future_returns_dispatched_id() {
        let observed: Arc<std::sync::Mutex<Option<CoreId>>> = Arc::new(std::sync::Mutex::new(None));
        let observed_for_future = observed.clone();
        let handle = launch_with_lanes(CoreId(5), None, 2, 16).expect("launch");
        handle
            .dispatch_send(Box::pin(async move {
                let id = current_core();
                *observed_for_future.lock().unwrap() = id;
            }))
            .expect("send");
        let deadline = Instant::now() + Duration::from_secs(1);
        while observed.lock().unwrap().is_none() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(*observed.lock().unwrap(), Some(CoreId(5)));
        handle.shutdown_and_join().expect("shutdown");
    }

    #[test]
    fn affinity_failure_does_not_block_launch() {
        // pass an out-of-range affinity; launch should still succeed (best-effort).
        let bogus = core_affinity::CoreId { id: usize::MAX };
        let handle = launch_with_lanes(CoreId(0), Some(bogus), 2, 16).expect("launch");
        handle.shutdown_and_join().expect("shutdown");
    }

    /// Bug A reproduction (generic cross-thread wake): a task awaits a
    /// future whose waker is fired from a thread other than the worker
    /// thread. Pre-fix, the cross-thread `TaskWaker::do_wake` pushes
    /// into `remote_ready` but does NOT signal the worker's reactor, so
    /// a worker parked on `reactor.turn(None)` (no I/O, no timer
    /// deadline) stays parked indefinitely.
    ///
    /// Repro shape: spawn one task that waits on an external flag.
    /// The task registers its waker on first poll, then returns Pending.
    /// The worker drains, polls once, and ends up parked on the reactor.
    /// A separate thread sets the flag and fires the stored waker.
    /// Without the fix the worker remains parked forever; we time out
    /// at 1s. With the fix the cross-thread wake fires a reactor
    /// `Wakeup`, the worker leaves `turn`, drains `remote_ready`, and
    /// completes the task in milliseconds.
    #[test]
    fn cross_thread_wake_unparks_worker_blocked_on_reactor() {
        use std::sync::Mutex;
        use std::sync::atomic::AtomicBool;
        use std::task::Waker;

        struct FlagFuture {
            flag: Arc<AtomicBool>,
            waker_slot: Arc<Mutex<Option<Waker>>>,
        }
        impl Future for FlagFuture {
            type Output = ();
            fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<()> {
                if self.flag.load(Ordering::Acquire) {
                    return Poll::Ready(());
                }
                *self.waker_slot.lock().expect("waker slot mutex") = Some(context.waker().clone());
                Poll::Pending
            }
        }

        let handle = launch_with_lanes(CoreId(0), None, 2, 16).expect("launch");
        let done = Arc::new(AtomicBool::new(false));
        let flag = Arc::new(AtomicBool::new(false));
        let waker_slot: Arc<Mutex<Option<Waker>>> = Arc::new(Mutex::new(None));

        let done_for_task = done.clone();
        let flag_for_task = flag.clone();
        let waker_for_task = waker_slot.clone();
        handle
            .dispatch_send(Box::pin(async move {
                FlagFuture {
                    flag: flag_for_task,
                    waker_slot: waker_for_task,
                }
                .await;
                done_for_task.store(true, Ordering::Release);
            }))
            .expect("dispatch task");

        // wait for the worker to register the task's waker and drop into
        // a steady parked state. 200ms is comfortably past
        // IDLE_PARK_THRESHOLD * spin cost.
        std::thread::sleep(Duration::from_millis(200));
        assert!(
            !done.load(Ordering::Acquire),
            "task should still be pending — flag not yet set",
        );

        // separate thread: set the flag and fire the stored waker.
        // This routes through TaskWaker::do_wake's CROSS-THREAD branch
        // because we're not on the worker thread.
        let flag_for_waker = flag.clone();
        let waker_for_waker = waker_slot.clone();
        let waker_thread = std::thread::spawn(move || {
            flag_for_waker.store(true, Ordering::Release);
            let waker = waker_for_waker
                .lock()
                .expect("waker mutex")
                .take()
                .expect("waker captured by first poll");
            waker.wake();
        });

        let deadline = Instant::now() + Duration::from_secs(1);
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        waker_thread.join().expect("waker thread join");
        assert!(
            done.load(Ordering::Acquire),
            "cross-thread wake must unpark a worker blocked on reactor.turn — \
             missing reactor signal in TaskWaker cross-thread branch",
        );
        handle.shutdown_and_join().expect("shutdown");
    }

    /// Bug A residual probe — narrower than the generic 2-wake test:
    /// a prime task that calls `runtime.spawn_background_blocking(...)`
    /// twice in succession on the same prime worker. Mirrors the
    /// bench's BgPool BlockingHashPipe pattern. If this hangs on the
    /// second call, the bug is in BgPool wake-chain across sequential
    /// awaits.
    #[cfg(feature = "runtime-prime-bgpool")]
    #[test]
    fn prime_task_does_two_sequential_spawn_background_blocking_calls() {
        use crate::os::runtime::PrimeRuntime;
        use proxima_runtime::{BackgroundPool, Runtime};
        use std::any::Any;
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize as StdAtomic;
        use std::sync::atomic::Ordering as StdOrdering;

        let pool: Arc<dyn BackgroundPool> =
            Arc::new(crate::os::background::ProximaBackgroundPool::new().expect("bg pool"));
        let runtime: Arc<dyn Runtime> = Arc::new(
            PrimeRuntime::new(1)
                .expect("prime runtime")
                .with_background_pool(pool),
        );
        let done = Arc::new(StdAtomic::new(0_usize));
        let done_for_task = done.clone();
        let runtime_for_task = runtime.clone();
        runtime
            .spawn_factory_on_core(
                CoreId(0),
                Box::new(move || {
                    let runtime = runtime_for_task;
                    Box::pin(async move {
                        eprintln!("[two-bg-test] task started");
                        for index in 0..2 {
                            eprintln!("[two-bg-test] iter {index} pre-spawn");
                            let work: Box<
                                dyn FnOnce() -> Result<
                                        Box<dyn Any + Send>,
                                        proxima_core::ProximaError,
                                    > + Send,
                            > = Box::new(move || {
                                eprintln!("[two-bg-test] iter {index} work executing on bg thread");
                                Ok(Box::new(index as u32) as Box<dyn Any + Send>)
                            });
                            eprintln!("[two-bg-test] iter {index} awaiting bg handle");
                            let value_any = runtime
                                .spawn_background_blocking(work)
                                .await
                                .expect("bg result");
                            eprintln!("[two-bg-test] iter {index} got result");
                            let value = value_any.downcast::<u32>().expect("downcast");
                            done_for_task.fetch_add(*value as usize + 1, StdOrdering::AcqRel);
                        }
                        eprintln!("[two-bg-test] task done");
                    }) as Pin<Box<dyn Future<Output = ()> + 'static>>
                }),
            )
            .expect("spawn factory");

        let deadline = Instant::now() + Duration::from_secs(5);
        while done.load(StdOrdering::Acquire) < 3 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        let final_value = done.load(StdOrdering::Acquire);
        assert_eq!(
            final_value, 3,
            "expected both bg calls to complete (final 3 = 1+2), got {final_value} — \
             second spawn_background_blocking hung",
        );
    }

    /// Bug A residual probe: two SEQUENTIAL cross-thread wakes from the
    /// same external thread. Tests whether `Wakeup`'s `needs_wake`
    /// arm/disarm cycle or `TaskWaker::do_wake`'s reactor signal has a
    /// re-arm hole across cycles. Bench-pattern repro confirms the
    /// SECOND BgPool await on the same prime worker hangs; if this
    /// unit test also hangs on its second wake, the bug is in the prime
    /// wake mechanism itself and a fix lives in this file.
    #[test]
    fn two_sequential_cross_thread_wakes_both_unpark_the_worker() {
        use futures::channel::oneshot;

        let handle = launch_with_lanes(CoreId(0), None, 2, 16).expect("launch");
        let done = Arc::new(AtomicUsize::new(0));
        let done_for_task = done.clone();

        let (sender1, receiver1) = oneshot::channel::<u32>();
        let (sender2, receiver2) = oneshot::channel::<u32>();
        handle
            .dispatch_send(Box::pin(async move {
                let value1 = receiver1.await.expect("oneshot1");
                done_for_task.fetch_add(value1 as usize, Ordering::AcqRel);
                let value2 = receiver2.await.expect("oneshot2");
                done_for_task.fetch_add(value2 as usize, Ordering::AcqRel);
            }))
            .expect("dispatch");

        // Let the worker poll once, hit Pending on receiver1, park.
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(done.load(Ordering::Acquire), 0);

        // First wake from a separate thread.
        let sender1_thread = std::thread::spawn(move || {
            sender1.send(10).expect("send1");
        });
        let deadline_first = Instant::now() + Duration::from_secs(1);
        while done.load(Ordering::Acquire) < 10 && Instant::now() < deadline_first {
            std::thread::sleep(Duration::from_millis(5));
        }
        sender1_thread.join().expect("sender1 thread");
        assert_eq!(
            done.load(Ordering::Acquire),
            10,
            "first cross-thread wake must unpark worker",
        );

        // Let the worker park on receiver2.
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(done.load(Ordering::Acquire), 10);

        // SECOND wake. Critical case: same task, same exec_id, same
        // remote_ready, same Wakeup. If the wake mechanism has an
        // arm/disarm re-arm hole, this hangs.
        let sender2_thread = std::thread::spawn(move || {
            sender2.send(20).expect("send2");
        });
        let deadline_second = Instant::now() + Duration::from_secs(1);
        while done.load(Ordering::Acquire) < 30 && Instant::now() < deadline_second {
            std::thread::sleep(Duration::from_millis(5));
        }
        sender2_thread.join().expect("sender2 thread");
        assert_eq!(
            done.load(Ordering::Acquire),
            30,
            "SECOND cross-thread wake must also unpark worker — \
             the bench's bg-pool sequential-request hang exactly matches \
             this if the second wake fails",
        );
        handle.shutdown_and_join().expect("shutdown");
    }

    /// Bug A reproduction (BgPool / oneshot path): mirrors the path used
    /// by `ProximaBackgroundPool::spawn` — a `futures::channel::oneshot`
    /// awaited inside a task spawned on the prime worker. The bg-pool
    /// thread sends on the oneshot, which fires the receiver-side waker
    /// from a thread other than the worker. Same root cause as the
    /// generic test above; this test pins the exact pattern that the
    /// `bench_h2_spawn_blocking/prime` arm exercises.
    #[test]
    fn cross_thread_oneshot_wake_unparks_worker_blocked_on_reactor() {
        use futures::channel::oneshot;

        let handle = launch_with_lanes(CoreId(0), None, 2, 16).expect("launch");
        let done = Arc::new(AtomicUsize::new(0));
        let done_for_task = done.clone();

        let (sender, receiver) = oneshot::channel::<u32>();
        handle
            .dispatch_send(Box::pin(async move {
                let value = receiver.await.expect("oneshot recv");
                done_for_task.fetch_add(value as usize, Ordering::AcqRel);
            }))
            .expect("dispatch task");

        // give the worker time to poll once, hit Pending, and park on
        // reactor.turn.
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(done.load(Ordering::Acquire), 0);

        // separate thread does the cross-thread send — exactly mirrors
        // what ProximaBackgroundPool's worker does on job completion.
        let sender_thread = std::thread::spawn(move || {
            sender.send(42).expect("oneshot send");
        });

        let deadline = Instant::now() + Duration::from_secs(1);
        while done.load(Ordering::Acquire) == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        sender_thread.join().expect("sender thread join");
        assert_eq!(
            done.load(Ordering::Acquire),
            42,
            "oneshot cross-thread wake must unpark worker blocked on reactor.turn",
        );
        handle.shutdown_and_join().expect("shutdown");
    }

    /// When the per-core inbox lane fills, `dispatch_send` returns
    /// `Err`. The bench at `benches/bench_spawn_burst.rs` exposed the
    /// bug: with the default lane capacity of 1024 and a 10k-task burst,
    /// the producer overflows. With a small lane (cap=8) we reproduce
    /// the failure in milliseconds: spawn far more than the lane can
    /// hold, deliberately NOT giving the worker time to drain, then
    /// observe that at least one send returns Err.
    ///
    /// The contract this test pins: **`dispatch_send` MUST surface
    /// overflow to the caller**. Higher layers (PrimeRuntime's
    /// `Runtime` trait impl) currently swallow this error — that's a
    /// separate bug, documented in the sibling test below.
    #[test]
    fn inbox_overflow_surfaces_at_dispatch_send() {
        // Launch a shard with a tiny lane (8 slots). To FORCE overflow
        // we hold the worker from draining by sleeping the spawned
        // tasks longer than our send loop takes. Each task parks for
        // 500ms on a barrier we never release; producer streams sends
        // faster than the worker can dequeue (it dequeues exactly 0
        // because the worker is busy polling the stuck task body).
        let handle = launch_with_lanes(CoreId(0), None, 2, 8).expect("launch");
        let stuck_at = Arc::new(std::sync::Barrier::new(2));
        let stuck_at_for_first = stuck_at.clone();
        // First task: blocks on the barrier on the worker thread.
        // Subsequent dispatch_send calls fill the lane behind it.
        handle
            .dispatch_send(Box::pin(async move {
                stuck_at_for_first.wait();
            }))
            .expect("first send fits");
        // Fill the lane. We have 8 slots; first task occupied one, so
        // we have 7 remaining slots. Send 7 to fill, then 1 more that
        // MUST fail.
        for _ in 0..7 {
            handle
                .dispatch_send(Box::pin(async move {}))
                .expect("fill-the-lane send fits");
        }
        // The 9th send (1st task + 7 fill = 8, this is the 9th) MUST
        // surface overflow.
        let result = handle.dispatch_send(Box::pin(async move {}));
        // Release the worker so it can drain and we don't leak a thread.
        stuck_at.wait();
        assert!(
            result.is_err(),
            "expected inbox overflow to surface at dispatch_send, got Ok"
        );
        handle.shutdown_and_join().expect("shutdown");
    }

    /// Counts how many sends are rejected when the lane is wedged. The
    /// historical name of this test was
    /// `runtime_spawn_on_core_silently_drops_on_inbox_overflow` — it
    /// pinned the (then-broken) behavior where `PrimeRuntime::spawn_on_core`
    /// returned `()` and silently discarded the dispatch_send error,
    /// causing batch dispatchers to hang in `while counter < N { ... }`.
    ///
    /// FIXED in the `SpawnError + spawn_on_core_blocking_with` API
    /// change: `Runtime::spawn_on_core` now returns
    /// `Result<(), SpawnError>` and callers explicitly choose to retry
    /// (via `spawn_on_core_blocking_with`) or drop. This test continues
    /// to verify the CoreShard-level signal — `dispatch_send` returns
    /// `Err(SpawnError::InboxFull)` for most of the 100 sends when the
    /// lane is wedged. See sibling test
    /// `runtime_spawn_on_core_returns_inbox_full_under_saturation` for
    /// the higher-level contract.
    #[test]
    fn dispatch_send_surfaces_inbox_full_under_saturation() {
        // Build a shard with a 4-slot lane. PrimeRuntime constructs
        // shards with sized::INBOX_CAPACITY (1024 default) — too large
        // to overflow cheaply in a test — so we go through CoreShard
        // directly to set the lane cap.
        let handle = launch_with_lanes(CoreId(0), None, 2, 4).expect("launch");
        let counter = Arc::new(AtomicUsize::new(0));
        let stuck_at = Arc::new(std::sync::Barrier::new(2));
        let stuck_at_for_first = stuck_at.clone();
        // Wedge the worker on a barrier — it cannot drain. To make the
        // wedge deterministic (the worker must be parked on barrier
        // BEFORE we start sending fillers, otherwise it could drain
        // them concurrently and the assertion's "≤ lane_cap completions"
        // invariant breaks), the wedge first flips an atomic so the
        // main thread can observe it has started executing.
        let wedge_running = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let wedge_running_for_first = wedge_running.clone();
        handle
            .dispatch_send(Box::pin(async move {
                wedge_running_for_first.store(true, Ordering::Release);
                stuck_at_for_first.wait();
            }))
            .expect("first send fits");
        // wait until the worker has actually polled the wedge and
        // entered barrier.wait. now and only now is the worker
        // guaranteed to be blocked; fillers cannot be drained mid-loop.
        while !wedge_running.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        // Fire 100 tasks via the CoreShardHandle. Each tries to bump
        // the counter when polled. Most will get Err(inbox full); the
        // CoreShardHandle ITSELF surfaces that, so this test isn't
        // about the Runtime trait yet — it's about what % of tasks
        // we'd lose if a naive caller (like the bench) does
        // fire-and-forget.
        let mut dropped = 0;
        for _ in 0..100 {
            let counter = counter.clone();
            if handle
                .dispatch_send(Box::pin(async move {
                    counter.fetch_add(1, Ordering::AcqRel);
                }))
                .is_err()
            {
                dropped += 1;
            }
        }
        // Release the worker. Now the barrier finishes; queued tasks
        // (the 3 that fit after the wedge) run. Tasks that were
        // rejected (96 of them) never increment the counter.
        stuck_at.wait();
        // Give the worker time to drain whatever queued.
        let deadline = Instant::now() + Duration::from_millis(500);
        while counter.load(Ordering::Acquire) < 3 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        // We sent 100. Most were rejected at dispatch_send. The wedge
        // task is popped from the lane the moment the worker calls
        // `tick()` — by the time main thread starts pushing fillers,
        // the lane has room for up to `lane_cap` fillers (the wedge
        // is in the executor, blocked on the barrier). After the
        // barrier releases, the worker drains those `lane_cap`
        // fillers. So `counter <= lane_cap` is the right bound, NOT
        // `lane_cap - 1`. (Pre-Bug-B, this test was timing-flaky
        // because `try_send` on lane 0 raced with the worker draining
        // lane 0; with `try_send_mpsc` the worker reliably pops the
        // wedge before main starts pushing.)
        const LANE_CAP: usize = 4;
        assert!(
            dropped >= 100 - LANE_CAP,
            "expected at least {} of 100 sends to be dropped \
             with a {LANE_CAP}-slot lane wedged behind a barrier, got dropped={dropped}, \
             counter={}",
            100 - LANE_CAP,
            counter.load(Ordering::Acquire),
        );
        let final_counter = counter.load(Ordering::Acquire);
        assert!(
            final_counter <= LANE_CAP,
            "expected at most {LANE_CAP} tasks to complete (the lane size), got {final_counter}",
        );
        handle.shutdown_and_join().expect("shutdown");
    }

    /// Higher-level contract: `Runtime::spawn_on_core` returns
    /// `Err(SpawnError::InboxFull)` when the target core's lane is
    /// saturated — callers can no longer be silently dropped on the
    /// floor. The `spawn_on_core_blocking_with` helper absorbs this by
    /// yield-looping until room appears, suitable for batch dispatchers.
    ///
    /// Constructed via `PrimeRuntime::new(2)` which uses the default
    /// 1024-slot lane capacity — overflowing requires either an
    /// artificial test capacity or sustained pressure. We use the
    /// blocking helper here against the real default to verify the
    /// helper drains under back-pressure that the bench harness
    /// previously hung on.
    #[cfg(feature = "runtime-prime-bgpool")]
    #[test]
    fn spawn_on_core_blocking_drains_against_inbox_back_pressure() {
        use crate::os::runtime::PrimeRuntime;
        use proxima_runtime::{Runtime, spawn_on_core_blocking_with};

        // 4-slot lane (artificial low cap so saturation is reachable in
        // a unit test) accessed through the Runtime trait via PrimeRuntime.
        // The runtime constructs shards via `launch_with_lanes` indirectly
        // through `core_shard::launch`; for this test we need a small cap,
        // so we build the runtime then verify the contract holds even
        // when saturation is repeatedly observed.
        let runtime: std::sync::Arc<dyn Runtime> =
            std::sync::Arc::new(PrimeRuntime::new(2).expect("build runtime"));
        let total: usize = 4_000;
        let counter = Arc::new(AtomicUsize::new(0));
        for index in 0..total {
            let counter = counter.clone();
            let core = CoreId(index % 2);
            // `_ = ...` because the helper returns Err only on
            // Disconnected, which a fresh runtime won't hit. The helper
            // internally yields on InboxFull until room appears.
            let _ = spawn_on_core_blocking_with(runtime.as_ref(), core, move || {
                let counter = counter.clone();
                Box::pin(async move {
                    counter.fetch_add(1, Ordering::AcqRel);
                })
            });
        }
        // Wait for all 4000 to drain (well under 1024 cap, but any
        // ordering with the consumer guarantees no silent drops).
        let deadline = Instant::now() + Duration::from_secs(5);
        while counter.load(Ordering::Acquire) < total && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            counter.load(Ordering::Acquire),
            total,
            "blocking helper must deliver every spawn — got {} of {total}",
            counter.load(Ordering::Acquire),
        );
    }

    /// D2 proof: a prime task dispatched onto the INVERTED worker calls raw
    /// `tokio::spawn` (no opt-in API) and that spawned tokio task runs to
    /// completion. Because the inverted worker ticks the prime executor inside
    /// `sister.block_on(...)`, the `tokio::spawn` here resolves to the sister
    /// and takes its LOCAL fast path. Completion is signalled via an
    /// `std::sync::mpsc` channel — no sleeps.
    #[cfg(feature = "prime-tokio-compat-inverted")]
    #[test]
    fn inverted_prime_task_raw_tokio_spawn_runs_to_completion() {
        let handle = launch_inverted_with_lanes(CoreId(0), None, 2, 16).expect("launch inverted");
        let (done_tx, done_rx) = std::sync::mpsc::channel::<u32>();
        handle
            .dispatch_factory(Box::new(move || {
                Box::pin(async move {
                    // raw tokio::spawn from a prime task — the transparent path.
                    let join = tokio::spawn(async move { 7_u32 });
                    let value = join.await.expect("inverted tokio task join");
                    done_tx.send(value).expect("send completion");
                }) as Pin<Box<dyn Future<Output = ()> + 'static>>
            }))
            .expect("dispatch factory");
        let observed = done_rx.recv().expect("inverted task never completed");
        assert_eq!(
            observed, 7,
            "raw tokio::spawn on inverted worker must complete"
        );
        handle.shutdown_and_join().expect("shutdown");
    }

    /// D2 burst: a prime task on the inverted worker loops `tokio::spawn` of
    /// many leaf tasks, each dropping a sender clone. `recv` blocks until a
    /// task runs or all clones are gone — deterministic, no sleep. Proves the
    /// inverted worker drives a burst of sister-spawned tasks to completion
    /// across iterations.
    #[cfg(feature = "prime-tokio-compat-inverted")]
    #[test]
    fn inverted_prime_task_spawns_burst_of_tokio_tasks() {
        const BURST: usize = 128;
        let handle = launch_inverted_with_lanes(CoreId(0), None, 2, 16).expect("launch inverted");
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        handle
            .dispatch_factory(Box::new(move || {
                Box::pin(async move {
                    for _ in 0..BURST {
                        let done_tx = done_tx.clone();
                        tokio::spawn(async move {
                            let _ = done_tx.send(());
                        });
                    }
                    drop(done_tx);
                }) as Pin<Box<dyn Future<Output = ()> + 'static>>
            }))
            .expect("dispatch factory");
        let mut seen = 0_usize;
        while done_rx.recv().is_ok() {
            seen += 1;
        }
        assert_eq!(
            seen, BURST,
            "every tokio task spawned from the inverted prime task must run",
        );
        handle.shutdown_and_join().expect("shutdown");
    }

    #[cfg(feature = "prime-tokio-compat-inverted")]
    #[test]
    fn inverted_prime_task_tokio_timer_fires() {
        // a prime task that directly awaits tokio::time::sleep is suspended in
        // PRIME's executor — not a sister task, so num_alive_tasks misses it.
        // this proves the inverted worker still drives the sister timer so the
        // sleep fires: the I/O/timer-fidelity path, not just raw spawn. the
        // sleep IS the behaviour under test; completion is observed via a
        // bounded recv so a broken timer fails the test instead of hanging.
        let handle = launch_inverted_with_lanes(CoreId(0), None, 2, 16).expect("launch inverted");
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        handle
            .dispatch_factory(Box::new(move || {
                Box::pin(async move {
                    tokio::time::sleep(std::time::Duration::from_millis(2)).await;
                    let _ = done_tx.send(());
                }) as Pin<Box<dyn Future<Output = ()> + 'static>>
            }))
            .expect("dispatch factory");
        let observed = done_rx.recv_timeout(std::time::Duration::from_secs(5));
        assert!(
            observed.is_ok(),
            "tokio::time::sleep awaited in an inverted prime task must fire",
        );
        handle.shutdown_and_join().expect("shutdown");
    }

    // C2b cross-reactor wake. linux-only (eventfd/epoll); runs on host-b.
    #[cfg(all(feature = "prime-tokio-compat-inverted", target_os = "linux"))]
    #[test]
    fn inverted_prime_inbox_wakes_unified_park_with_sister_io_waiting() {
        // hold the worker in the unified sister park via a long-lived sister
        // task, then dispatch a fresh prime task. it must run promptly: the
        // prime inbox wakeup writes prime's eventfd, which surfaces on prime's
        // epoll fd, which the sister AsyncFd is parked on. a lost cross-reactor
        // wake (the bug C2b exists to prevent) would hang this test.
        let handle = launch_inverted_with_lanes(CoreId(0), None, 2, 16).expect("launch inverted");
        handle
            .dispatch_factory(Box::new(|| {
                Box::pin(async {
                    tokio::spawn(async {
                        tokio::time::sleep(std::time::Duration::from_secs(30)).await;
                    });
                }) as Pin<Box<dyn Future<Output = ()> + 'static>>
            }))
            .expect("dispatch sister-io factory");
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        handle
            .dispatch_factory(Box::new(move || {
                Box::pin(async move {
                    let _ = done_tx.send(());
                }) as Pin<Box<dyn Future<Output = ()> + 'static>>
            }))
            .expect("dispatch wake factory");
        let woke = done_rx.recv_timeout(std::time::Duration::from_secs(5));
        assert!(
            woke.is_ok(),
            "prime dispatch must wake the unified sister park (C2b cross-reactor bridge)",
        );
        handle.shutdown_and_join().expect("shutdown");
    }

    /// Closes the "prime has two disconnected time sources" defect: the
    /// worker's REAL `TimerWheel<StdClock>` (not `prime::core::timer`'s
    /// own, already-mockable `TestClock`) now reads a shared
    /// `proxima_clock::TickCell` in `Virtual` mode instead of
    /// `Instant::now()`. A timer scheduled 25 SIMULATED seconds out fires
    /// once the test advances the cell by exactly that much — no
    /// `std::thread::sleep` anywhere in this test. `recv_timeout(2s)` is
    /// only a hang guard: under the old always-`Instant::now()` clock the
    /// deadline could not be reached for 25 real seconds, so this test
    /// would time out and fail — it only passes because the fix routes
    /// the wheel's "now" through the cell the test drives directly.
    #[test]
    fn virtual_clock_fires_timer_when_cell_is_advanced_with_zero_wall_clock_sleep() {
        use proxima_clock::ticks::Ticks;

        const SIMULATED_SECONDS: u64 = 25;
        const SIMULATED_MILLIS: u64 = SIMULATED_SECONDS * 1_000;

        // absolute deadline, fixed up front (NOT `current_tick() + delta`
        // read inside the async task): that read only happens at POLL
        // time, which — being cross-thread-scheduled — could land AFTER
        // this test's `cell.set` below, silently pushing the deadline
        // another `SIMULATED_MILLIS` out and turning a real bug into a
        // flaky pass. Starting the cell at `Ticks::ZERO` makes the
        // absolute deadline and the simulated delta the same number.
        let cell = Arc::new(TickCell::new(Ticks::ZERO));
        let handle = launch_with_virtual_clock(CoreId(97), None, 2, 16, cell.clone())
            .expect("launch virtual-clock worker");

        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        handle
            .dispatch_factory(Box::new(move || {
                Box::pin(async move {
                    timer_at(SIMULATED_MILLIS).await;
                    let _ = done_tx.send(());
                }) as Pin<Box<dyn Future<Output = ()> + 'static>>
            }))
            .expect("dispatch timer factory");

        // advance the SAME cell the worker's wheel reads, then nudge the
        // worker (any dispatch fires its `Wakeup`) so a parked reactor
        // interrupts its in-flight `epoll_wait`/`kevent` timeout and
        // rechecks the timer against the new tick immediately, rather
        // than waiting out whatever real-ms timeout it last computed.
        cell.set(Ticks::from_raw(SIMULATED_MILLIS));
        handle
            .dispatch_send(Box::pin(async {}))
            .expect("nudge worker to recheck the timer wheel");

        done_rx.recv_timeout(Duration::from_secs(2)).expect(
            "timer must fire from the virtual advance alone; a real 25s wait would \
                 exceed this 2s bound, proving no wall-clock sleep drove the fire",
        );
        handle.shutdown_and_join().expect("shutdown");
    }

    /// Part 2 proof: the worker itself jumps the virtual clock to the
    /// earliest pending deadline when it finds nothing runnable — NO
    /// `cell.set` anywhere in this test (contrast with the test above,
    /// which drives the cell by hand). Three tasks sleep for 1s, 5s and
    /// 30s of SIMULATED time; without auto-advance this would take 36
    /// real seconds and this test would time out. Asserts the completion
    /// ORDER (not just "all three eventually finish") — a buggy
    /// auto-advance that jumps straight to the far deadline and skips the
    /// near ones would still pass a total-time-only check but would fail
    /// this one.
    #[test]
    fn auto_advance_fires_multiple_timers_in_order_with_no_manual_cell_set() {
        const ONE_SECOND_MILLIS: u64 = 1_000;
        const FIVE_SECONDS_MILLIS: u64 = 5_000;
        const THIRTY_SECONDS_MILLIS: u64 = 30_000;

        let cell = Arc::new(TickCell::new(Ticks::ZERO));
        let handle = launch_with_virtual_clock(CoreId(98), None, 2, 16, cell)
            .expect("launch virtual-clock worker");

        let order: Arc<std::sync::Mutex<Vec<u64>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();

        for deadline in [
            THIRTY_SECONDS_MILLIS,
            ONE_SECOND_MILLIS,
            FIVE_SECONDS_MILLIS,
        ] {
            // dispatch order deliberately scrambled relative to deadline
            // order — completion order must reflect DEADLINE order, not
            // dispatch order.
            let order_for_task = order.clone();
            let done_tx_for_task = done_tx.clone();
            handle
                .dispatch_factory(Box::new(move || {
                    Box::pin(async move {
                        timer_at(deadline).await;
                        order_for_task
                            .lock()
                            .expect("order mutex poisoned")
                            .push(deadline);
                        let _ = done_tx_for_task.send(());
                    }) as Pin<Box<dyn Future<Output = ()> + 'static>>
                }))
                .expect("dispatch sleeper factory");
        }
        drop(done_tx);

        let started = Instant::now();
        // three real recvs, one per completing task — the hang guard is
        // real time (2s); the property under test is that this NEVER
        // gets anywhere near it because no real sleep happens at all.
        for _ in 0..3 {
            done_rx.recv_timeout(Duration::from_secs(2)).expect(
                "all three simulated sleeps (1s/5s/30s) must complete via auto-advance \
                     alone; a real wait would take 36s and blow well past this 2s bound",
            );
        }
        let elapsed = started.elapsed();

        handle.shutdown_and_join().expect("shutdown");

        assert_eq!(
            *order.lock().expect("order mutex poisoned"),
            vec![
                ONE_SECOND_MILLIS,
                FIVE_SECONDS_MILLIS,
                THIRTY_SECONDS_MILLIS
            ],
            "completion order must match simulated deadline order (1s, then 5s, then 30s) — \
             proves auto-advance stepped through each deadline in turn rather than skipping \
             straight to the last one",
        );
        assert!(
            elapsed < Duration::from_millis(500),
            "36 simulated seconds must resolve in well under 500ms of wall clock \
             (got {elapsed:?}) — auto-advance must jump the clock, not wait it out",
        );
    }

    #[test]
    fn run_on_this_thread_returns_root_output() {
        let output = run_on_this_thread(CoreId(0), async { 42_u32 }).expect("root completes");

        assert_eq!(output, 42);
    }

    #[test]
    fn root_awaiting_timer_completes_on_calling_thread() {
        let caller = thread::current().id();

        let (inside, waited) = run_on_this_thread(CoreId(0), async {
            let started = current_tick();
            timer_at(started + 5).await;
            (thread::current().id(), current_tick() - started)
        })
        .expect("root completes");

        assert_eq!(inside, caller);
        assert!(
            waited >= 5,
            "timer fired after {waited} ticks, wanted at least 5"
        );
    }
    #[cfg(unix)]
    fn nonblocking_pipe() -> (OwnedFd, OwnedFd) {
        let mut fds = [0 as libc::c_int; 2];
        // SAFETY: fds is a valid two-element array for pipe to fill.
        let rc = unsafe { libc::pipe(fds.as_mut_ptr()) };
        assert_eq!(rc, 0, "pipe must succeed");
        for fd in fds {
            // SAFETY: fd was just opened by pipe above.
            let rc = unsafe { libc::fcntl(fd, libc::F_SETFL, libc::O_NONBLOCK) };
            assert_eq!(rc, 0, "fcntl O_NONBLOCK must succeed");
            // SAFETY: fd was just opened by pipe above.
            let rc = unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
            assert_eq!(rc, 0, "fcntl FD_CLOEXEC must succeed");
        }
        // SAFETY: each fd is open, owned by no one else, and wrapped exactly once.
        unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) }
    }

    #[cfg(unix)]
    fn reader_woke_before_deadline<S: WakeStrategy>() -> bool {
        const DEADLINE_MILLIS: Tick = 300;
        let (reader, writer) = nonblocking_pipe();

        run_on_this_thread_as::<S, _>(CoreId(0), async move {
            let mut gate = Readiness::new(reader.as_raw_fd());
            let mut deadline = pin!(timer_at(current_tick() + DEADLINE_MILLIS));
            let mut retries = 0_u32;
            drop(writer);
            std::future::poll_fn(|context| {
                if deadline.as_mut().poll(context).is_ready() {
                    return Poll::Ready(false);
                }
                loop {
                    match gate.poll(context).expect("gate poll on a live pipe") {
                        ReadyState::Retry => retries += 1,
                        ReadyState::Parked | ReadyState::OffWorker => return Poll::Pending,
                    }
                    if retries >= 2 {
                        return Poll::Ready(true);
                    }
                }
            })
            .await
        })
        .expect("root completes")
    }

    #[cfg(unix)]
    #[test]
    fn hangup_runtime_wakes_pipe_reader_standard_runtime_does_not() {
        let standard = reader_woke_before_deadline::<Standard>();
        let hangup = reader_woke_before_deadline::<Hangup>();

        #[cfg(target_os = "linux")]
        assert_eq!((standard, hangup), (false, true));
        #[cfg(target_os = "macos")]
        assert_eq!((standard, hangup), (true, true));
    }

    #[cfg(unix)]
    #[test]
    fn self_waking_root_still_lets_socket_event_through() {
        use super::super::readiness::{Readiness, ReadyState};
        use std::io::Write;
        use std::os::fd::AsRawFd;
        use std::os::unix::net::UnixStream;

        const FLOOD_ITERATIONS: u32 = 10_000;
        const WRITE_AT: u32 = 10;
        let (mut writer, reader) = UnixStream::pair().expect("socketpair");
        reader.set_nonblocking(true).expect("nonblocking reader");

        let opened_at = run_on_this_thread(CoreId(0), async move {
            let mut gate = Readiness::new(reader.as_raw_fd());
            let mut parked_before = false;
            for iteration in 0..FLOOD_ITERATIONS {
                if iteration == WRITE_AT {
                    writer.write_all(b"x").expect("write one byte to the peer");
                }
                let mut yielded = false;
                let state = std::future::poll_fn(|context| {
                    if yielded {
                        return Poll::Ready(());
                    }
                    yielded = true;
                    context.waker().wake_by_ref();
                    Poll::Pending
                });
                state.await;
                let outcome = std::future::poll_fn(|context| {
                    Poll::Ready(gate.poll(context).expect("gate poll on a live socketpair"))
                })
                .await;
                match outcome {
                    ReadyState::Retry if parked_before => return Some(iteration),
                    ReadyState::Parked => parked_before = true,
                    ReadyState::Retry | ReadyState::OffWorker => {}
                }
            }
            None
        })
        .expect("root completes");

        let opened = opened_at.expect("gate opened before the flood ended");
        let bound = WRITE_AT + EVENT_INTERVAL + 2;
        eprintln!("gate opened at iteration {opened}, bound {bound}, flood {FLOOD_ITERATIONS}");
        assert!(opened < FLOOD_ITERATIONS);
        assert!(opened <= bound, "gate opened at {opened}, bound {bound}");
    }
}
