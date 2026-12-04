//! Host fallback driver — one long-lived timer thread serves every wake.
//!
//! `schedule_wake` inserts the waker into a `BTreeMap` keyed by `(deadline,
//! insertion sequence)` and signals a condvar when the new entry becomes the
//! earliest; the single timer thread (one per driver instance, started lazily on
//! the first wake, holding an `Arc` of the instance's queue) sleeps until the first key's deadline, fires every due waker, and parks
//! again. The OS thread count is fixed at one no matter how many wakes are scheduled.
//!
//! A future dropped before its deadline calls `cancel_wake`, which looks only
//! at the keys sharing that deadline and removes the matching waker: O(log n)
//! plus the entries sharing the deadline, with no stale entry left behind, so
//! the queue never holds the waker, or what the waker owns, past the drop.
//!
//! The right driver under heavy timer workloads is still `prime-wheel` or
//! `embassy-time`; this one trades throughput for needing nothing but `std`.
//!
//! The lock is `std::sync::Mutex` + `Condvar`: this crate sits below
//! `proxima-primitives` (so the canonical `sync::blocking::Mutex` is out of
//! reach) and the timer thread is a real parked thread, the one case a
//! blocking lock plus condvar exists for. The module is std-gated.

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::task::Waker;
use std::time::Duration;

use crate::time::{Driver, Instant};

type Key = (std::time::Instant, u64);

/// Singleton driver instance — referenced by the static binding emitted
/// by `proxima-core`'s `build.rs` when `timer = "std-thread"`.
pub static DRIVER: StdThreadDriver = StdThreadDriver::new();

/// State for the host-thread driver. The epoch and the shared queue are
/// created lazily on first use and the timer thread is spawned lazily on the
/// first wake, so the driver remains construct-in-static-context. Every
/// instance owns its own queue and thread.
pub struct StdThreadDriver {
    epoch: OnceLock<std::time::Instant>,
    shared: OnceLock<Arc<Shared>>,
}

/// What the timer thread and the callers both touch; the thread owns an `Arc`
/// clone, so it never needs a `'static` borrow of the driver.
struct Shared {
    queue: Mutex<TimerQueue>,
    wakeup: Condvar,
}

struct TimerQueue {
    wakes: BTreeMap<Key, Waker>,
    next_sequence: u64,
    thread_started: bool,
}

impl TimerQueue {
    fn pop_due(&mut self, now: std::time::Instant) -> Option<Waker> {
        let first = self.wakes.first_entry()?;
        if first.key().0 > now {
            return None;
        }
        Some(first.remove())
    }

    fn remove_matching(&mut self, target: std::time::Instant, waker: &Waker) -> Option<Waker> {
        let key = self
            .wakes
            .range((target, 0)..=(target, u64::MAX))
            .find(|(_, held)| held.will_wake(waker))
            .map(|(key, _)| *key)?;
        self.wakes.remove(&key)
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, TimerQueue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn run(&self) {
        let mut queue = self.lock();
        loop {
            let now = std::time::Instant::now();
            let mut due = Vec::new();
            while let Some(waker) = queue.pop_due(now) {
                due.push(waker);
            }
            if !due.is_empty() {
                drop(queue);
                due.into_iter().for_each(Waker::wake);
                queue = self.lock();
                continue;
            }
            let head = queue.wakes.first_key_value().map(|(key, _)| key.0);
            queue = match head {
                Some(target) => self.wait_until(queue, target.saturating_duration_since(now)),
                None => self
                    .wakeup
                    .wait(queue)
                    .unwrap_or_else(PoisonError::into_inner),
            };
        }
    }

    fn wait_until<'a>(
        &self,
        queue: MutexGuard<'a, TimerQueue>,
        timeout: Duration,
    ) -> MutexGuard<'a, TimerQueue> {
        self.wakeup
            .wait_timeout(queue, timeout)
            .unwrap_or_else(PoisonError::into_inner)
            .0
    }
}

impl StdThreadDriver {
    /// Const-constructible so a crate can own its own `static` queue and timer
    /// thread (prime's off-worker fallback does) without binding it as the
    /// crate's time driver; binding is chosen by `time-driver-*` features.
    pub const fn new() -> Self {
        Self {
            epoch: OnceLock::new(),
            shared: OnceLock::new(),
        }
    }

    /// Wakes currently queued; cancelled wakes leave no entry behind.
    pub fn pending(&self) -> usize {
        self.shared
            .get()
            .map_or(0, |shared| shared.lock().wakes.len())
    }

    /// OS timer threads this instance has started: 0 before the first wake,
    /// then exactly 1 no matter how many wakes are pending.
    pub fn timer_threads(&self) -> usize {
        self.shared
            .get()
            .map_or(0, |shared| usize::from(shared.lock().thread_started))
    }

    fn epoch(&self) -> std::time::Instant {
        *self.epoch.get_or_init(std::time::Instant::now)
    }

    fn shared(&self) -> &Arc<Shared> {
        self.shared.get_or_init(|| {
            Arc::new(Shared {
                queue: Mutex::new(TimerQueue {
                    wakes: BTreeMap::new(),
                    next_sequence: 0,
                    thread_started: false,
                }),
                wakeup: Condvar::new(),
            })
        })
    }

    fn start_thread(shared: &Arc<Shared>, queue: &mut TimerQueue) -> bool {
        if queue.thread_started {
            return true;
        }
        let owned = Arc::clone(shared);
        let spawned = std::thread::Builder::new()
            .name("proxima-timer".into())
            .spawn(move || owned.run());
        queue.thread_started = spawned.is_ok();
        queue.thread_started
    }
}

impl Default for StdThreadDriver {
    fn default() -> Self {
        Self::new()
    }
}

impl Driver for StdThreadDriver {
    fn cancel_wake(&self, deadline: Instant, waker: &Waker) {
        let Some(shared) = self.shared.get() else {
            return;
        };
        let target = self.epoch() + deadline.into_monotonic();
        let cancelled = shared.lock().remove_matching(target, waker);
        // a waker can own a task holding another timer future, whose drop locks the queue
        drop(cancelled);
    }

    fn now(&self) -> Instant {
        let elapsed = std::time::Instant::now().saturating_duration_since(self.epoch());
        Instant::from_monotonic(elapsed)
    }

    fn schedule_wake(&self, deadline: Instant, waker: Waker) {
        let target = self.epoch() + deadline.into_monotonic();
        let shared = self.shared();
        let mut queue = shared.lock();
        if !Self::start_thread(shared, &mut queue) {
            drop(queue);
            waker.wake();
            return;
        }
        let sequence = queue.next_sequence;
        queue.next_sequence = sequence.wrapping_add(1);
        let becomes_head = queue
            .wakes
            .first_key_value()
            .is_none_or(|(head, _)| target < head.0);
        queue.wakes.insert((target, sequence), waker);
        drop(queue);
        if becomes_head {
            shared.wakeup.notify_one();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::Wake;

    struct Counting(AtomicUsize);

    impl Wake for Counting {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn counting() -> Arc<Counting> {
        Arc::new(Counting(AtomicUsize::new(0)))
    }

    fn far_deadline(driver: &StdThreadDriver, seconds: u64) -> Instant {
        driver.now() + Duration::from_secs(seconds)
    }

    #[test]
    fn cancel_removes_only_the_matching_entry_and_releases_the_waker() {
        let driver = &DRIVER;
        let kept = counting();
        let dropped = counting();
        let deadline = far_deadline(driver, 3600);
        driver.schedule_wake(deadline, Waker::from(kept.clone()));
        driver.schedule_wake(deadline, Waker::from(dropped.clone()));

        driver.cancel_wake(deadline, &Waker::from(dropped.clone()));

        assert_eq!(Arc::strong_count(&dropped), 1, "queue released its clone");
        assert_eq!(Arc::strong_count(&kept), 2, "other waker stays queued");
        driver.cancel_wake(deadline, &Waker::from(kept.clone()));
        assert_eq!(Arc::strong_count(&kept), 1);
    }

    #[test]
    fn cancel_at_a_different_deadline_leaves_the_entry_queued() {
        let driver = &DRIVER;
        let owner = counting();
        let waker = Waker::from(owner.clone());
        let deadline = far_deadline(driver, 3601);
        driver.schedule_wake(deadline, waker.clone());

        driver.cancel_wake(far_deadline(driver, 3602), &waker);
        assert_eq!(Arc::strong_count(&owner), 3, "entry still queued");

        driver.cancel_wake(deadline, &waker);
        assert_eq!(Arc::strong_count(&owner), 2);
    }

    #[test]
    fn due_entries_pop_in_deadline_then_insertion_order() {
        let mut queue = TimerQueue {
            wakes: BTreeMap::new(),
            next_sequence: 0,
            thread_started: false,
        };
        let base = std::time::Instant::now();
        let order = [counting(), counting(), counting()];
        queue.wakes.insert(
            (base + Duration::from_secs(2), 0),
            Waker::from(order[0].clone()),
        );
        queue.wakes.insert(
            (base + Duration::from_secs(1), 1),
            Waker::from(order[1].clone()),
        );
        queue.wakes.insert(
            (base + Duration::from_secs(1), 2),
            Waker::from(order[2].clone()),
        );

        let now = base + Duration::from_secs(1);
        for expected in [&order[1], &order[2]] {
            let popped = queue.pop_due(now).expect("due entry");
            assert!(popped.will_wake(&Waker::from(expected.clone())));
        }
        assert!(queue.pop_due(now).is_none(), "later deadline stays");
    }
}
