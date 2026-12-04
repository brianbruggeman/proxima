//! Link-time timer hooks that back `proxima_core::time`'s
//! `time-driver-prime-wheel`.
//!
//! proxima-core cannot cargo-depend on prime — prime depends on
//! proxima-core directly (`prime/Cargo.toml`), so a `proxima-core -> prime`
//! edge would cycle. The prime-wheel driver is therefore wired by LINKAGE, not by a
//! dep: proxima-core's `time` module declares three `extern "Rust"` symbols
//! and calls them through its `ExternalDriver`; prime defines them here
//! with `#[unsafe(no_mangle)]`. The linker ties the two crates together in
//! the final binary with zero dependency edge — the `#[global_allocator]`
//! pattern applied to the timer driver.
//!
//! Each call routes to the CALLING worker's per-core timer wheel via
//! prime's thread-local, so the symbols are global yet every call stays
//! per-core — the same Send-but-per-worker contract as the prime TCP
//! acceptor.
//!
//! `std` is unconditional here despite the crate being no_std-capable:
//! `lib.rs` gates this module on `runtime-prime-reactor`, and that feature
//! itself names `std` (`Cargo.toml`), so a no_std build never reaches this
//! file. Writing `#[cfg(not(feature = "std"))]` fallbacks would be dead
//! arms describing a configuration that cannot be selected.
//!
//! `#[cfg(not(test))]`: `cargo test -p proxima-prime` dev-depends (transitively,
//! through the `proxima` umbrella crate needed for the `#[proxima::test]`
//! macro) on a second, normally-compiled copy of this same `prime` package
//! alongside the `--test`-compiled crate under test — mirrors
//! `proxima-core`'s own `external.rs` test host, which self-hosts these
//! same symbols under `#[cfg(test)]` for the opposite reason (no real
//! provider linked there). Here a real provider IS linked (the other prime
//! copy), so the `--test` copy must NOT also define these `#[unsafe(no_mangle)]`
//! symbols — two definitions of an unmangled symbol in one binary is a
//! linker error, not a Rust-level conflict (rustc's per-instantiation name
//! hashing doesn't apply to `no_mangle`), and GNU ld/rust-lld enforce it
//! even where the two are never both needed.

use core::task::Waker;
use core::time::Duration;

use proxima_core::time::Driver;
use proxima_core::time::Instant;
use proxima_core::time::drivers::std_thread::StdThreadDriver;

#[cfg(not(test))]
use crate::os::core_shard;

/// Backs `proxima_core::time::now()` under prime-wheel — milliseconds since
/// the calling worker's shard launched.
#[cfg(not(test))]
#[unsafe(no_mangle)]
pub extern "Rust" fn proxima_time_external_now_millis() -> u64 {
    // on a prime worker: the per-core wheel (hot path, unchanged). off a
    // worker — a tokio-hosted client in a mixed-runtime binary that links
    // prime — the wheel is unreachable, so read a monotonic wall clock
    // instead of aborting.
    match core_shard::current_tick_checked() {
        Some(tick) => tick,
        None => fallback_now_millis(),
    }
}

/// Off-worker timers (a tokio-hosted client in a binary that links prime) share one
/// cancellable timer thread. `deadline_millis` is read on FALLBACK's own clock,
/// so schedule and cancel derive the same queue key from the same number.
static FALLBACK: StdThreadDriver = StdThreadDriver::new();

fn fallback_now_millis() -> u64 {
    FALLBACK.now().into_monotonic().as_millis() as u64
}

fn fallback_instant(deadline_millis: u64) -> Instant {
    Instant::from_monotonic(Duration::from_millis(deadline_millis))
}

/// Backs `proxima_core::time`'s `schedule_wake` — registers `waker` on the
/// calling worker's timer wheel to fire at `deadline_millis`.
#[cfg(not(test))]
#[unsafe(no_mangle)]
pub extern "Rust" fn proxima_time_external_schedule_wake(deadline_millis: u64, waker: Waker) {
    // on a worker: the per-core wheel. off a worker (a tokio-hosted client
    // whose binary links prime): the shared fallback timer thread, whose
    // entries cancel_wake can remove.
    if core_shard::on_worker() {
        core_shard::schedule_wake(deadline_millis, waker);
    } else {
        fallback_schedule_wake(deadline_millis, waker);
    }
}

/// Backs `proxima_core::time`'s `cancel_wake` — removes the registration
/// `proxima_time_external_schedule_wake` made on the calling worker's wheel.
/// Off a worker it removes the entry from the shared fallback timer queue.
#[cfg(not(test))]
#[unsafe(no_mangle)]
pub extern "Rust" fn proxima_time_external_cancel_wake(deadline_millis: u64, waker: &Waker) {
    if core_shard::on_worker() {
        core_shard::cancel_wake(deadline_millis, waker);
    } else {
        fallback_cancel_wake(deadline_millis, waker);
    }
}

fn fallback_schedule_wake(deadline_millis: u64, waker: Waker) {
    FALLBACK.schedule_wake(fallback_instant(deadline_millis), waker);
}

fn fallback_cancel_wake(deadline_millis: u64, waker: &Waker) {
    FALLBACK.cancel_wake(fallback_instant(deadline_millis), waker);
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::Wake;
    use std::time::Instant as StdInstant;

    use super::*;

    struct Counting(AtomicUsize);

    impl Wake for Counting {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn counting() -> Arc<Counting> {
        Arc::new(Counting(AtomicUsize::new(0)))
    }

    fn deadline_in(delay: Duration) -> u64 {
        fallback_now_millis() + delay.as_millis() as u64
    }

    fn wait_for_wakes(counter: &Counting, expected: usize) -> bool {
        let give_up = StdInstant::now() + Duration::from_secs(5);
        while StdInstant::now() < give_up {
            if counter.0.load(Ordering::SeqCst) >= expected {
                return true;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        false
    }

    #[test]
    fn cancelling_a_dropped_hour_long_timer_releases_its_waker_at_once() {
        let owner = counting();
        let waker = Waker::from(owner.clone());
        let deadline = deadline_in(Duration::from_secs(3600));

        fallback_schedule_wake(deadline, waker.clone());
        assert_eq!(Arc::strong_count(&owner), 3, "queue holds one clone");

        fallback_cancel_wake(deadline, &waker);
        assert_eq!(Arc::strong_count(&owner), 2, "queue released its clone");
        drop(waker);
        assert_eq!(Arc::strong_count(&owner), 1);
    }

    #[test]
    fn cancelling_one_of_two_same_deadline_wakes_leaves_the_other_firing() {
        let owner = counting();
        let waker = Waker::from(owner.clone());
        let deadline = deadline_in(Duration::from_millis(150));

        fallback_schedule_wake(deadline, waker.clone());
        fallback_schedule_wake(deadline, waker.clone());
        fallback_cancel_wake(deadline, &waker);

        assert!(wait_for_wakes(&owner, 1), "surviving entry fires");
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(
            owner.0.load(Ordering::SeqCst),
            1,
            "cancelled entry never fires"
        );
    }

    #[test]
    fn pending_timers_share_one_thread() {
        let owner = counting();
        let waker = Waker::from(owner.clone());
        let deadline = deadline_in(Duration::from_secs(7200));

        (0..64).for_each(|_| fallback_schedule_wake(deadline, waker.clone()));

        assert!(FALLBACK.pending() >= 64, "all 64 are queued");
        assert_eq!(FALLBACK.timer_threads(), 1, "64 pending timers, one thread");
        (0..64).for_each(|_| fallback_cancel_wake(deadline, &waker));
        assert_eq!(Arc::strong_count(&owner), 2, "cancel released every entry");
    }
}
