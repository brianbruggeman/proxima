//! The cooperative max reduce on Metal in the narrowest accumulator row the dialect spells, against the
//! CPU evaluator. The lane seed and the non-leader identity are spelled in that row (not in the wide
//! scalar's text), so the kernel must still fold to the same maximum.
#![cfg(all(feature = "metal", target_os = "macos"))]
// workspace lints deny unwrap/expect and an integration test binary is not cfg(test), so a failed fixture read must be an allowed panic.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use omega::msl::dialect::Msl;
use omega::render::HardwareScalar;
use proxima_numeric::{DType, NumericFormat, NumericPolicy};
use proxima_tensor::test_support::Lcg;
use proxima_tensor::{
    Extent, IndexMap, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp, append,
    evaluate, projection,
};

const ROWS: u32 = 4;
const FOLD: u32 = 4096;

fn max_program(dtype: DType) -> (Vec<Op>, NodeId) {
    let mut program = Vec::new();
    let input = append(
        &mut program,
        Op::Input {
            dtype,
            shape: vec![Extent::Static(ROWS), Extent::Static(FOLD)],
            name: None,
        },
    );
    let reduced = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype,
            body: ScalarOp::Maximum,
            init: ReduceInit::NegativeInfinity,
            operand: input,
            in_map: IndexMap::Affine(projection(2, &[0, 1])),
            out_map: IndexMap::Affine(projection(2, &[0])),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    (program, reduced)
}

#[test]
fn the_narrow_row_cooperative_max_matches_the_cpu() {
    let narrow = HardwareScalar::narrowest(&Msl).expect("metal spells at least one scalar row");
    let dtype = DType::Layout(narrow.layout());
    let mut lcg = Lcg(29);
    let data: Vec<_> = (0..ROWS * FOLD)
        .map(|_| lcg.next_unit() * 8.0 - 4.0)
        .collect();
    let dense = NumericFormat::default()
        .to_dtype()
        .expect("the default format is a dense scalar");
    let (dense_program, dense_reduced) = max_program(dense);
    let cpu = evaluate(&dense_program, &[], &[&data], &[dense_reduced])
        .expect("the cpu evaluates the max");
    let (program, reduced) = max_program(dtype);
    let blocks = [QuantizedBlock::from(&data[..])];
    let plan = omega::plan(
        &program,
        &[],
        &blocks,
        &[reduced],
        NumericPolicy::llama_relaxed(),
    )
    .expect("metal plans the narrow max");
    let run = omega::execute_plan(&plan, &blocks).expect("metal runs the narrow max");
    let expected = cpu.root();
    let got = run.root();
    assert_eq!(got.len(), ROWS as usize, "one maximum per row");
    for (row, (value, want)) in got.iter().zip(expected).enumerate() {
        assert!(value.is_finite(), "row {row}: metal produced {value}");
        assert!(
            (value - want).abs() <= want.abs() * 2.0e-3 + 1.0e-3,
            "row {row}: metal {value} disagrees with the cpu {want}"
        );
    }
}
