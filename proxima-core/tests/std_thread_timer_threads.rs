//! The std-thread timer driver serves every wake from one thread: scheduling
//! thousands of timeouts must not grow the process thread count.
#![cfg(all(target_os = "linux", feature = "time-driver-std-thread"))]

use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll};
use core::time::Duration;
use std::task::Waker;

use proxima_core::time::timeout;

struct PendingFor {
    remaining: u32,
}

impl Future for PendingFor {
    type Output = u32;
    fn poll(mut self: Pin<&mut Self>, _context: &mut Context<'_>) -> Poll<u32> {
        if self.remaining == 0 {
            return Poll::Ready(7);
        }
        self.remaining -= 1;
        Poll::Pending
    }
}

fn thread_count() -> Result<usize, String> {
    let status = std::fs::read_to_string("/proc/self/status").map_err(|error| error.to_string())?;
    let line = status
        .lines()
        .find(|line| line.starts_with("Threads:"))
        .ok_or("no Threads line")?;
    let count = line.split_whitespace().nth(1).ok_or("no count")?;
    count.parse().map_err(|error| format!("{error}"))
}

#[test]
fn a_thousand_finished_and_a_thousand_repolled_timeouts_leave_thread_count_flat()
-> Result<(), String> {
    let start = thread_count()?;
    let mut context = Context::from_waker(Waker::noop());

    for _ in 0..1000 {
        let mut finished = Box::pin(timeout(Duration::from_secs(5), async { 7_u32 }));
        assert!(matches!(
            finished.as_mut().poll(&mut context),
            Poll::Ready(Ok(7))
        ));
    }
    for _ in 0..1000 {
        let mut repolled = Box::pin(timeout(Duration::from_secs(5), PendingFor { remaining: 4 }));
        for _ in 0..4 {
            assert!(repolled.as_mut().poll(&mut context).is_pending());
        }
        assert!(matches!(
            repolled.as_mut().poll(&mut context),
            Poll::Ready(Ok(7))
        ));
    }

    let end = thread_count()?;
    eprintln!("thread_count start={start} end={end}");
    assert!(end <= start + 2, "threads grew from {start} to {end}");
    Ok(())
}
