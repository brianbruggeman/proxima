//! Deterministic driver for tests. Time advances only when the test
//! explicitly calls [`MockDriver::advance`]; pending wakers fire when
//! their deadline crosses the mock clock.
//!
//! Currently requires `std` (uses `std::sync::Mutex`). An alloc-only
//! mock is a follow-up — would need `spin::Mutex` or
//! `critical_section::Mutex` as a no_std-compatible substitute.

use core::task::Waker;
use core::time::Duration;
use std::sync::Mutex;
use std::vec::Vec;

use crate::time::{Driver, Instant};

/// Singleton — referenced by the static binding when `timer = "mock"`.
pub static DRIVER: MockDriver = MockDriver::new();

/// Deterministic clock + waker registry.
pub struct MockDriver {
    state: Mutex<MockState>,
}

struct MockState {
    now: Duration,
    pending: Vec<(Instant, Waker)>,
}

impl MockDriver {
    /// Construct in a static context — both inner fields are
    /// const-constructible.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: Mutex::new(MockState {
                now: Duration::ZERO,
                pending: Vec::new(),
            }),
        }
    }

    /// Advance the mock clock by `delta` and wake any registrations
    /// whose deadline has matured.
    pub fn advance(&self, delta: Duration) {
        let to_wake = {
            let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
            state.now = state.now.saturating_add(delta);
            let cutoff = Instant::from_monotonic(state.now);
            let mut still_pending = Vec::with_capacity(state.pending.len());
            let mut fired = Vec::new();
            for entry in state.pending.drain(..) {
                if entry.0 <= cutoff {
                    fired.push(entry.1);
                } else {
                    still_pending.push(entry);
                }
            }
            state.pending = still_pending;
            fired
        };
        for waker in to_wake {
            waker.wake();
        }
    }

    /// Reset the mock clock to zero and discard all registrations.
    /// Useful between tests.
    pub fn reset(&self) {
        let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        state.now = Duration::ZERO;
        state.pending.clear();
    }
}

impl Default for MockDriver {
    fn default() -> Self {
        Self::new()
    }
}

impl Driver for MockDriver {
    fn now(&self) -> Instant {
        let state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        Instant::from_monotonic(state.now)
    }

    fn cancel_wake(&self, deadline: Instant, waker: &Waker) {
        let cancelled = {
            let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
            let position = state.pending.iter().position(|(held_deadline, held)| {
                *held_deadline == deadline && held.will_wake(waker)
            });
            position.map(|index| state.pending.remove(index))
        };
        // dropping a waker can re-enter this driver, so it happens after the unlock
        drop(cancelled);
    }

    fn schedule_wake(&self, deadline: Instant, waker: Waker) {
        let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        let now = Instant::from_monotonic(state.now);
        if deadline <= now {
            drop(state);
            waker.wake();
        } else {
            state.pending.push((deadline, waker));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::sync::Arc;
    use alloc::task::Wake;
    use core::sync::atomic::{AtomicUsize, Ordering};

    struct WakeCount(AtomicUsize);

    impl Wake for WakeCount {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::AcqRel);
        }
    }

    #[test]
    fn mock_driver_never_wakes_before_the_deadline() {
        let driver = MockDriver::new();
        let counter = Arc::new(WakeCount(AtomicUsize::new(0)));
        let deadline = Instant::from_monotonic(Duration::from_micros(10_500));
        driver.schedule_wake(deadline, Waker::from(counter.clone()));

        driver.advance(Duration::from_nanos(10_499_999));
        assert_eq!(counter.0.load(Ordering::Acquire), 0, "woken one ns early");

        driver.advance(Duration::from_nanos(1));
        assert_eq!(
            counter.0.load(Ordering::Acquire),
            1,
            "not woken at deadline"
        );
    }

    #[test]
    fn cancelled_wake_never_fires_and_releases_the_waker() {
        let driver = MockDriver::new();
        let counter = Arc::new(WakeCount(AtomicUsize::new(0)));
        let waker = Waker::from(counter.clone());
        let deadline = Instant::from_monotonic(Duration::from_millis(40));
        driver.schedule_wake(deadline, waker.clone());
        assert_eq!(Arc::strong_count(&counter), 3, "driver holds a clone");

        driver.cancel_wake(deadline, &waker);
        driver.advance(Duration::from_millis(50));

        assert_eq!(counter.0.load(Ordering::Acquire), 0, "cancelled wake fired");
        assert_eq!(Arc::strong_count(&counter), 2, "driver released its clone");
    }

    #[test]
    fn cancel_leaves_other_wakers_at_the_same_deadline() {
        let driver = MockDriver::new();
        let kept = Arc::new(WakeCount(AtomicUsize::new(0)));
        let dropped = Arc::new(WakeCount(AtomicUsize::new(0)));
        let deadline = Instant::from_monotonic(Duration::from_millis(40));
        driver.schedule_wake(deadline, Waker::from(kept.clone()));
        driver.schedule_wake(deadline, Waker::from(dropped.clone()));

        driver.cancel_wake(deadline, &Waker::from(dropped.clone()));
        driver.advance(Duration::from_millis(40));

        assert_eq!(kept.0.load(Ordering::Acquire), 1);
        assert_eq!(dropped.0.load(Ordering::Acquire), 0);
    }
}
