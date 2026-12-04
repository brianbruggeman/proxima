//! Host fallback driver — one long-lived timer thread serves every wake.
//!
//! `schedule_wake` pushes `(deadline, waker)` onto a deadline-ordered heap and
//! signals a condvar when the new entry becomes the earliest; the single timer
//! thread (started lazily on the first wake) sleeps until the head deadline,
//! fires every due waker, and parks again. The OS thread count is fixed at one
//! no matter how many wakes are scheduled; a wake whose future already
//! finished costs a queued entry until its deadline, never a thread.
//!
//! The right driver under heavy timer workloads is still `prime-wheel` or
//! `embassy-time`; this one trades throughput for needing nothing but `std`.
//!
//! The lock is `std::sync::Mutex` + `Condvar`: this crate sits below
//! `proxima-primitives` (so the canonical `sync::blocking::Mutex` is out of
//! reach) and the timer thread is a real parked thread, the one case a
//! blocking lock plus condvar exists for. The module is std-gated.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::task::Waker;
use std::time::Duration;

use crate::time::{Driver, Instant};

/// Singleton driver instance — referenced by the static binding emitted
/// by `proxima-core`'s `build.rs` when `timer = "std-thread"`.
pub static DRIVER: StdThreadDriver = StdThreadDriver {
    epoch: OnceLock::new(),
    queue: Mutex::new(TimerQueue {
        heap: BinaryHeap::new(),
        next_sequence: 0,
        thread_started: false,
    }),
    wakeup: Condvar::new(),
};

/// State for the host-thread driver. The epoch is captured lazily on
/// first use and the timer thread is spawned lazily on the first wake, so
/// the driver remains construct-in-static-context.
pub struct StdThreadDriver {
    epoch: OnceLock<std::time::Instant>,
    queue: Mutex<TimerQueue>,
    wakeup: Condvar,
}

struct TimerQueue {
    heap: BinaryHeap<Entry>,
    next_sequence: u64,
    thread_started: bool,
}

struct Entry {
    target: std::time::Instant,
    sequence: u64,
    waker: Waker,
}

impl PartialEq for Entry {
    fn eq(&self, other: &Self) -> bool {
        self.target == other.target && self.sequence == other.sequence
    }
}

impl Eq for Entry {}

impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Entry {
    // reversed so the std max-heap pops the earliest deadline first
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .target
            .cmp(&self.target)
            .then_with(|| other.sequence.cmp(&self.sequence))
    }
}

impl StdThreadDriver {
    fn epoch(&self) -> std::time::Instant {
        *self.epoch.get_or_init(std::time::Instant::now)
    }

    fn lock(&self) -> MutexGuard<'_, TimerQueue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn start_thread(&'static self, queue: &mut TimerQueue) -> bool {
        if queue.thread_started {
            return true;
        }
        let spawned = std::thread::Builder::new()
            .name("proxima-timer".into())
            .spawn(move || self.run());
        queue.thread_started = spawned.is_ok();
        queue.thread_started
    }

    fn run(&self) {
        let mut queue = self.lock();
        loop {
            let now = std::time::Instant::now();
            let mut due = Vec::new();
            while queue.heap.peek().is_some_and(|entry| entry.target <= now) {
                if let Some(entry) = queue.heap.pop() {
                    due.push(entry.waker);
                }
            }
            if !due.is_empty() {
                drop(queue);
                due.into_iter().for_each(Waker::wake);
                queue = self.lock();
                continue;
            }
            let head = queue.heap.peek().map(|entry| entry.target);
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

impl Driver for StdThreadDriver {
    fn now(&self) -> Instant {
        let elapsed = std::time::Instant::now().saturating_duration_since(self.epoch());
        Instant::from_monotonic(elapsed)
    }

    fn schedule_wake(&self, deadline: Instant, waker: Waker) {
        let target = self.epoch() + deadline.into_monotonic();
        let mut queue = self.lock();
        // `self` is only ever the `DRIVER` static: fields are private and there
        // is no constructor, so the timer thread may borrow it for 'static.
        if !DRIVER.start_thread(&mut queue) {
            drop(queue);
            waker.wake();
            return;
        }
        let sequence = queue.next_sequence;
        queue.next_sequence = sequence.wrapping_add(1);
        let becomes_head = queue.heap.peek().is_none_or(|head| target < head.target);
        queue.heap.push(Entry {
            target,
            sequence,
            waker,
        });
        drop(queue);
        if becomes_head {
            self.wakeup.notify_one();
        }
    }
}
