//! Stage totals are process-global atomics read with snapshot-and-reset, so a
//! test measuring its own execution also sees every concurrent thread's. This
//! gate runs two real forwards at once and asserts each thread's totals are
//! exactly its own, which only holds when the read is scoped to the thread.

#![cfg(all(
    feature = "cpu",
    feature = "metal",
    feature = "instrument",
    target_os = "macos"
))]
// every expect below runs against the forward fixture this helper builds itself; a failure is the test failing
#![allow(clippy::expect_used)]

use std::sync::Barrier;

use omega::metal::{MetalStageTotals, metal_stage_totals};
use proxima_numeric::NumericPolicy;
use proxima_telemetry::metric::Counter;

mod support;
use support::{as_named_blocks, real_forward_fixture};

fn measure(repeats: u64, start: &Barrier) -> MetalStageTotals {
    let (program, symbols, roots, owned) = real_forward_fixture();
    let named = as_named_blocks(&owned);
    let plan =
        omega::metal::plan_named(&program, &symbols, &named, &roots, NumericPolicy::default())
            .expect("metal plans the real forward");
    omega::metal::execute_plan_named(&plan, &named).expect("warm-up execution");
    start.wait();
    Counter::isolated(|| {
        let _ = metal_stage_totals();
        for _ in 0..repeats {
            omega::metal::execute_plan_named(&plan, &named).expect("measured execution");
        }
        metal_stage_totals()
    })
}

#[test]
fn concurrent_forwards_each_measure_exactly_their_own_gpu_executions() {
    let per_run = measure(1, &Barrier::new(1)).gpu_exec_calls;
    assert!(
        per_run > 0,
        "degenerate gate: one forward must execute on the gpu"
    );

    let start = Barrier::new(2);
    let (short, long) = std::thread::scope(|scope| {
        let short = scope.spawn(|| measure(3, &start));
        let long = scope.spawn(|| measure(11, &start));
        (
            short.join().expect("short thread"),
            long.join().expect("long thread"),
        )
    });

    assert_eq!(short.gpu_exec_calls, 3 * per_run);
    assert_eq!(long.gpu_exec_calls, 11 * per_run);
}
