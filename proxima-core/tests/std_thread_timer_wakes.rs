//! Deadline ordering and elapse behaviour of the std-thread timer driver.
#![cfg(feature = "time-driver-std-thread")]

use core::time::Duration;
use std::time::Instant;

use futures::executor::block_on;
use proxima_core::time::{Elapsed, sleep, timeout};

#[test]
fn an_earlier_deadline_scheduled_after_a_later_one_fires_on_time() -> Result<(), String> {
    let long = std::thread::spawn(|| block_on(sleep(Duration::from_secs(2))));
    std::thread::sleep(Duration::from_millis(50));

    let start = Instant::now();
    block_on(sleep(Duration::from_millis(20)));
    let waited = start.elapsed();

    eprintln!("short sleep waited {waited:?}");
    assert!(
        waited >= Duration::from_millis(15),
        "fired early: {waited:?}"
    );
    assert!(
        waited < Duration::from_millis(200),
        "blocked behind the 2s wake: {waited:?}"
    );
    long.join().map_err(|_| "long sleeper panicked".to_string())
}

#[test]
fn a_timeout_that_elapses_returns_elapsed_near_its_deadline() {
    let start = Instant::now();
    let outcome: Result<(), Elapsed> = block_on(timeout(
        Duration::from_millis(50),
        std::future::pending::<()>(),
    ));
    let waited = start.elapsed();

    assert!(outcome.is_err());
    assert!(
        waited >= Duration::from_millis(45),
        "fired early: {waited:?}"
    );
    assert!(
        waited < Duration::from_millis(250),
        "fired late: {waited:?}"
    );
}
