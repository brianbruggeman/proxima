//! A `Keep::Scan` fold carries ONE accumulator across every outer line, in line order: that is
//! `proxima_tensor::cpu::evaluate`'s `run_scan` (`accumulator` and `seeded` are declared before
//! its outer-line loop). Metal must compute the same result for any number of outer lines.

#![cfg(all(feature = "metal", target_os = "macos"))]

use proxima_numeric::{DType, NumericPolicy, Numerics};
use proxima_tensor::test_support::Lcg;
use proxima_tensor::{
    Extent, IndexMap, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp, append,
    projection,
};

type TestResult = Result<(), String>;

fn scan_program(
    numerics: &Numerics,
    outer: &[u32],
    width: u32,
    body: ScalarOp,
    init: ReduceInit,
) -> Result<(Vec<Op>, NodeId), String> {
    let layout = numerics
        .accumulator
        .element_layout()
        .ok_or("the accumulator is not a scalar layout")?;
    let dtype = DType::Layout(layout);
    let rank = outer.len() + 1;
    let dims: Vec<u16> = (0..rank as u16).collect();
    let mut shape: Vec<Extent> = outer.iter().map(|extent| Extent::Static(*extent)).collect();
    shape.push(Extent::Static(width));
    let mut program = Vec::new();
    let source = append(
        &mut program,
        Op::Input {
            dtype,
            shape,
            name: None,
        },
    );
    let scan = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype,
            body,
            init,
            operand: source,
            in_map: IndexMap::Affine(projection(rank as u16, &dims)),
            out_map: IndexMap::Affine(projection(rank as u16, &dims)),
            keep: Keep::Scan,
            name: None,
        }),
    );
    Ok((program, scan))
}

fn check(outer: &[u32], width: u32, body: ScalarOp, init: ReduceInit) -> TestResult {
    let numerics = Numerics::default();
    let count = outer.iter().product::<u32>() as usize * width as usize;
    let mut lcg = Lcg(0x5CA7 + count as u64);
    let data: Vec<_> = (0..count).map(|_| lcg.next_unit()).collect();
    let (program, scan) = scan_program(&numerics, outer, width, body, init)?;

    let metal = omega::execute(
        &program,
        &[],
        &[QuantizedBlock::from(&data[..])],
        &[scan],
        NumericPolicy::default(),
    )
    .map_err(|error| format!("metal failed the scan: {error}"))?;
    let cpu = proxima_tensor::cpu::evaluate(&program, &[], &[&data], &[scan])
        .map_err(|error| format!("cpu failed the scan: {error}"))?;

    let actual = metal.root();
    let expected = cpu.root();
    assert_eq!(actual.len(), count, "the scan must write every element");
    assert_eq!(
        expected.len(),
        count,
        "the oracle must produce every element"
    );
    let first = actual
        .iter()
        .zip(expected)
        .enumerate()
        .find(|(_, (left, right))| (**left - **right).abs() > 1e-4);
    match first {
        Some((index, (left, right))) => Err(format!(
            "outer {outer:?} width {width} {body:?}: first mismatch at {index}: metal={left} cpu={right}"
        )),
        None => Ok(()),
    }
}

#[test]
fn a_metal_scan_over_one_outer_line_matches_the_cpu() -> TestResult {
    check(&[1], 16, ScalarOp::Add, ReduceInit::Zero)?;
    check(&[1], 16, ScalarOp::Maximum, ReduceInit::NegativeInfinity)
}

#[test]
fn a_metal_scan_over_two_outer_lines_carries_the_accumulator_like_the_cpu() -> TestResult {
    check(&[2], 16, ScalarOp::Add, ReduceInit::Zero)?;
    check(&[2], 16, ScalarOp::Maximum, ReduceInit::NegativeInfinity)
}

#[test]
fn a_metal_scan_over_several_outer_lines_carries_the_accumulator_like_the_cpu() -> TestResult {
    check(&[3], 16, ScalarOp::Add, ReduceInit::Zero)?;
    check(&[16], 128, ScalarOp::Add, ReduceInit::Zero)?;
    check(&[16], 128, ScalarOp::Maximum, ReduceInit::NegativeInfinity)?;
    check(&[2, 4], 32, ScalarOp::Add, ReduceInit::Zero)
}
