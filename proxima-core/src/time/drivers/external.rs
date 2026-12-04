//! Link-time external driver. `now` / `schedule_wake` / `cancel_wake` are provided by
//! *another crate* in the final binary via three `extern "Rust"` symbols —
//! there is NO cargo dependency edge, so a per-core runtime (prime) can
//! back `proxima_core::time`'s timer without the `prime -> proxima-pipe ->
//! proxima-core -> prime` cycle a direct dep would form. This is the
//! `#[global_allocator]` pattern applied to the timer driver: upstream
//! references the symbol, downstream provides it, the linker ties them.
//!
//! Selected by the `time-driver-prime-wheel` feature (and any future
//! link-injected backend). If the feature is on but no crate exports the
//! symbols, the binary fails to LINK — the correct, loud failure for
//! "asked for prime-wheel without linking the runtime that provides it".

use core::task::Waker;
use core::time::Duration;

use crate::time::{Driver, Instant};

unsafe extern "Rust" {
    // monotonic milliseconds on the providing runtime's clock.
    fn proxima_time_external_now_millis() -> u64;
    fn proxima_time_external_schedule_wake(deadline_millis: u64, waker: Waker);
    fn proxima_time_external_cancel_wake(deadline_millis: u64, waker: &Waker);
}

/// Singleton — referenced by the build.rs binding when a link-injected
/// driver (e.g. `time-driver-prime-wheel`) is active.
pub static DRIVER: ExternalDriver = ExternalDriver;

/// Zero-sized driver routing every call to the link-time symbols the
/// final binary's runtime crate provides.
pub struct ExternalDriver;

impl Driver for ExternalDriver {
    fn now(&self) -> Instant {
        let millis = unsafe { proxima_time_external_now_millis() };
        Instant::from_monotonic(Duration::from_millis(millis))
    }

    fn cancel_wake(&self, deadline: Instant, waker: &Waker) {
        let deadline_millis = ceil_millis(deadline.into_monotonic());
        unsafe { proxima_time_external_cancel_wake(deadline_millis, waker) }
    }

    fn schedule_wake(&self, deadline: Instant, waker: Waker) {
        let deadline_millis = ceil_millis(deadline.into_monotonic());
        unsafe { proxima_time_external_schedule_wake(deadline_millis, waker) }
    }
}

/// Round UP to whole milliseconds: the `Driver` contract is "woken at or after
/// the deadline", and the link-time provider only speaks milliseconds, so a
/// floor would fire a sub-millisecond deadline early.
fn ceil_millis(deadline: Duration) -> u64 {
    let whole = deadline.as_millis();
    let rounded = if deadline.subsec_nanos().is_multiple_of(1_000_000) {
        whole
    } else {
        whole + 1
    };
    u64::try_from(rounded).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_millisecond_deadline_is_unchanged() {
        assert_eq!(ceil_millis(Duration::from_millis(250)), 250);
    }

    #[test]
    fn sub_millisecond_deadline_rounds_up_not_down() {
        assert_eq!(ceil_millis(Duration::from_micros(10_500)), 11);
        assert_eq!(ceil_millis(Duration::from_nanos(1)), 1);
    }

    #[test]
    fn rounded_deadline_is_never_before_the_requested_one() {
        let requested = Duration::new(3, 999_999_999);
        assert!(Duration::from_millis(ceil_millis(requested)) >= requested);
    }
}

// the crate's own test binary links no runtime crate to provide the symbols,
// yet workspace feature-unification can bind this driver anyway. self-host
// with a wall clock + wake thread so `cargo test` links and the timer tests
// exercise the real external-dispatch path. real consumers keep the loud
// link failure documented above.
#[cfg(all(test, proxima_external_driver))]
mod test_host {
    use core::task::Waker;
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    fn epoch() -> Instant {
        static EPOCH: OnceLock<Instant> = OnceLock::new();
        *EPOCH.get_or_init(Instant::now)
    }

    #[unsafe(no_mangle)]
    extern "Rust" fn proxima_time_external_now_millis() -> u64 {
        u64::try_from(epoch().elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    #[unsafe(no_mangle)]
    extern "Rust" fn proxima_time_external_schedule_wake(deadline_millis: u64, waker: Waker) {
        let now_millis = proxima_time_external_now_millis();
        let delay = Duration::from_millis(deadline_millis.saturating_sub(now_millis));
        std::thread::spawn(move || {
            std::thread::sleep(delay);
            waker.wake();
        });
    }

    pub(super) static CANCELLED_DEADLINES: Mutex<Vec<u64>> = Mutex::new(Vec::new());

    #[unsafe(no_mangle)]
    extern "Rust" fn proxima_time_external_cancel_wake(deadline_millis: u64, _waker: &Waker) {
        CANCELLED_DEADLINES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(deadline_millis);
    }
}

#[cfg(all(test, proxima_external_driver))]
mod cancel_tests {
    use super::*;

    #[test]
    fn cancel_wake_forwards_the_millisecond_ceiling_of_the_deadline() {
        let deadline = Instant::from_monotonic(Duration::from_micros(7_250_500));

        ExternalDriver.cancel_wake(deadline, Waker::noop());

        let seen = test_host::CANCELLED_DEADLINES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(seen.contains(&7_251), "ceil of 7250.5 ms, saw {seen:?}");
    }
}
