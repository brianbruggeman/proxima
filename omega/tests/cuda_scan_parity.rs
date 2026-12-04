//! A `Keep::Scan` fold restarts its accumulator at every outer line: that is
//! `proxima_tensor::cpu::evaluate`'s `run_scan` (`accumulator` and `seeded` are declared inside
//! its outer-line loop). CUDA must compute the same result for any number of outer lines.
//! Needs a real NVIDIA device; without one the plan or the launch fails and so does the test.

#![cfg(all(feature = "cpu", feature = "cuda-driver"))]

use omega::backend::{Engine, GpuDriver, execute_plan_named, plan_named};
use proxima_numeric::{NumericPolicy, Numerics};
use proxima_tensor::cpu::Evaluated;
use proxima_tensor::test_support::Lcg;
use proxima_tensor::{NodeId, Op, QuantizedBlock, ReduceInit, ScalarOp};

mod scan_support;

use scan_support::{compare, scan_len, scan_program};

type TestResult = Result<(), String>;

const INPUT: &str = "scan_input";

fn run_on<'a, T>(
    engine: Engine,
    driver: Option<GpuDriver>,
    program: &[Op],
    scan: NodeId,
    data: &'a [T],
) -> Result<Evaluated, String>
where
    QuantizedBlock<'a>: From<&'a [T]>,
{
    let named = [(INPUT, QuantizedBlock::from(data))];
    let policy = NumericPolicy::default();
    let mut plan = plan_named(engine, driver, program, &[], &named, &[scan], policy)
        .map_err(|error| format!("{engine:?} failed to plan the scan: {error}"))?;
    execute_plan_named(&mut plan, &named)
        .map_err(|error| format!("{engine:?} failed the scan: {error}"))
}

fn check(outer: &[u32], width: u32, body: ScalarOp, init: ReduceInit) -> TestResult {
    let count = scan_len(outer, width);
    let mut lcg = Lcg(0x5CA7 + count as u64);
    let data: Vec<_> = (0..count).map(|_| lcg.next_unit()).collect();
    let numerics = Numerics::default();
    let (program, scan) = scan_program(&numerics, outer, width, body, init, Some(INPUT))?;
    let cuda = run_on(Engine::Gpu, Some(GpuDriver::Cuda), &program, scan, &data)?;
    let cpu = run_on(Engine::Cpu, None, &program, scan, &data)?;
    compare(
        &format!("cuda outer {outer:?} width {width} {body:?}"),
        &cuda,
        &cpu,
    )
}

#[test]
fn a_cuda_scan_over_one_outer_line_matches_the_cpu() -> TestResult {
    check(&[1], 16, ScalarOp::Add, ReduceInit::Zero)?;
    check(&[1], 128, ScalarOp::Add, ReduceInit::Zero)?;
    check(&[1], 16, ScalarOp::Maximum, ReduceInit::NegativeInfinity)
}

#[test]
fn a_cuda_scan_over_two_outer_lines_restarts_the_accumulator_like_the_cpu() -> TestResult {
    check(&[2], 16, ScalarOp::Add, ReduceInit::Zero)?;
    check(&[2], 128, ScalarOp::Add, ReduceInit::Zero)?;
    check(&[2], 16, ScalarOp::Maximum, ReduceInit::NegativeInfinity)
}

#[test]
fn a_cuda_scan_over_several_outer_lines_restarts_the_accumulator_like_the_cpu() -> TestResult {
    check(&[3], 16, ScalarOp::Add, ReduceInit::Zero)?;
    check(&[16], 128, ScalarOp::Add, ReduceInit::Zero)?;
    check(&[16], 128, ScalarOp::Maximum, ReduceInit::NegativeInfinity)?;
    check(&[2, 4], 32, ScalarOp::Add, ReduceInit::Zero)
}
