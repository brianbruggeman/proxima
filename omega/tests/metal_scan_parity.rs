//! A `Keep::Scan` fold restarts its accumulator at every outer line: that is
//! `proxima_tensor::cpu::evaluate`'s `run_scan` (`accumulator` and `seeded` are declared inside
//! its outer-line loop). Metal must compute the same result for any number of outer lines.

#![cfg(all(feature = "metal", target_os = "macos"))]

use proxima_numeric::{NumericPolicy, Numerics};
use proxima_tensor::cpu::Evaluated;
use proxima_tensor::test_support::Lcg;
use proxima_tensor::{NodeId, Op, QuantizedBlock, ReduceInit, ScalarOp};

mod scan_support;

use scan_support::{compare, scan_len, scan_program};

type TestResult = Result<(), String>;

fn run_metal<'a, T>(program: &[Op], scan: NodeId, data: &'a [T]) -> Result<Evaluated, String>
where
    QuantizedBlock<'a>: From<&'a [T]>,
{
    let blocks = [QuantizedBlock::from(data)];
    omega::execute(program, &[], &blocks, &[scan], NumericPolicy::default())
        .map_err(|error| format!("metal failed the scan: {error}"))
}

fn check(outer: &[u32], width: u32, body: ScalarOp, init: ReduceInit) -> TestResult {
    let count = scan_len(outer, width);
    let mut lcg = Lcg(0x5CA7 + count as u64);
    let data: Vec<_> = (0..count).map(|_| lcg.next_unit()).collect();
    let (program, scan) = scan_program(&Numerics::default(), outer, width, body, init, None)?;
    let metal = run_metal(&program, scan, &data)?;
    let cpu = proxima_tensor::cpu::evaluate(&program, &[], &[&data[..]], &[scan])
        .map_err(|error| format!("cpu failed the scan: {error}"))?;
    compare(
        &format!("metal outer {outer:?} width {width} {body:?}"),
        &metal,
        &cpu,
    )
}

#[test]
fn a_metal_scan_over_one_outer_line_matches_the_cpu() -> TestResult {
    check(&[1], 16, ScalarOp::Add, ReduceInit::Zero)?;
    check(&[1], 128, ScalarOp::Add, ReduceInit::Zero)?;
    check(&[1], 16, ScalarOp::Maximum, ReduceInit::NegativeInfinity)
}

#[test]
fn a_metal_scan_over_two_outer_lines_restarts_the_accumulator_like_the_cpu() -> TestResult {
    check(&[2], 16, ScalarOp::Add, ReduceInit::Zero)?;
    check(&[2], 128, ScalarOp::Add, ReduceInit::Zero)?;
    check(&[2], 16, ScalarOp::Maximum, ReduceInit::NegativeInfinity)
}

#[test]
fn a_metal_scan_over_several_outer_lines_restarts_the_accumulator_like_the_cpu() -> TestResult {
    check(&[3], 16, ScalarOp::Add, ReduceInit::Zero)?;
    check(&[16], 128, ScalarOp::Add, ReduceInit::Zero)?;
    check(&[16], 128, ScalarOp::Maximum, ReduceInit::NegativeInfinity)?;
    check(&[2, 4], 32, ScalarOp::Add, ReduceInit::Zero)
}
