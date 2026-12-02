//! The Metal reduce kernel text, pinned at the lowered emit path (`lower` under Metal's facts, then
//! `emit_with_knobs`) before the reduce family moves onto one shared `render::reduce` body. The
//! recorded files in `src/msl_reduce_golden/` are what that body must reproduce for Metal. Set
//! `PROXIMA_WRITE_MSL_REDUCE_GOLDEN` to re-record them. Metal's scan text is not
//! pinned: `render::scan` is the one scan body CUDA and WGSL pin, and the `metal_scan_parity` test
//! holds it to the CPU oracle's carried accumulator.

use proxima_numeric::{NumericFormat, NumericPolicy};
use proxima_tensor::{BoundOp, ScalarOp};

use super::elementwise_golden_tests::narrow_tanh_op;
use super::tests::elementwise_tanh_op;
use super::*;
use crate::reduce_golden_cases_tests::{
    ROWS, WIDE_FOLD, assert_golden, dense_product_reduce, gathered_row_sum, last_axis_reduce,
    middle_axis_sum, packed_weight_product, row_sum_with_bias_epilogue, single_output_sum,
    super_block_format,
};

const WRITE_VAR: &str = "PROXIMA_WRITE_MSL_REDUCE_GOLDEN";
const SMALL_FOLD: u32 = 8;
const GATHERED_FOLD: u32 = 2048;
// 2^21 rows of 2048 reach 2^32 elements, past the 2^30 the 32-bit walk may span
const OVER_REACH_VOCAB: u32 = 1 << 21;
// nine 32-element blocks: not a multiple of the 256 the row-blocked packed kernel needs, so `packed_row_block` declines
const FLAT_BLOCK_RUN_FOLD: u32 = 288;
const FLAT_BLOCK_ELEMENTS: u16 = 32;

fn pin(name: &str, bound: &BoundOp, policy: NumericPolicy) -> String {
    let kernel = emit_with_knobs(bound, policy, &EmitKnobs::default()).expect("the reduce renders");
    let path = format!(
        "{}/src/msl_reduce_golden/{name}.msl",
        env!("CARGO_MANIFEST_DIR")
    );
    assert_golden(WRITE_VAR, &path, name, &kernel.source);
    kernel.source
}

fn folds_as_tree(bound: &BoundOp, policy: NumericPolicy) -> bool {
    lowered(bound, policy, &EmitKnobs::default()).reduce_folds_as_tree
}

#[test]
fn metal_reduce_kernel_text_is_pinned_for_serial_last_axis_sum() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = last_axis_reduce(dtype, ROWS, SMALL_FOLD, ScalarOp::Add);
    assert!(!folds_as_tree(&bound, NumericPolicy::default()));
    pin("serial_last_axis_sum", &bound, NumericPolicy::default());
}

#[test]
fn metal_reduce_kernel_text_is_pinned_for_middle_axis_sum() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = middle_axis_sum(dtype, ROWS, SMALL_FOLD, 3);
    pin("middle_axis_sum", &bound, NumericPolicy::default());
}

#[test]
fn metal_reduce_kernel_text_is_pinned_for_max() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = last_axis_reduce(dtype, ROWS, SMALL_FOLD, ScalarOp::Maximum);
    pin("max", &bound, NumericPolicy::default());
}

#[test]
fn metal_reduce_kernel_text_is_pinned_for_tree_fold() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = last_axis_reduce(dtype, ROWS, WIDE_FOLD, ScalarOp::Add);
    assert!(
        folds_as_tree(&bound, NumericPolicy::llama_relaxed()),
        "the case pins the cooperative form"
    );
    pin("tree_fold", &bound, NumericPolicy::llama_relaxed());
}

#[test]
fn metal_reduce_kernel_text_is_pinned_for_tree_fold_max() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = last_axis_reduce(dtype, ROWS, WIDE_FOLD, ScalarOp::Maximum);
    assert!(
        folds_as_tree(&bound, NumericPolicy::llama_relaxed()),
        "the case pins the cooperative form"
    );
    let source = pin("tree_fold_max", &bound, NumericPolicy::llama_relaxed());
    assert!(source.contains("-INFINITY"), "the seed is the max identity");
}

#[test]
fn metal_reduce_kernel_text_is_pinned_for_tree_fold_min() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = last_axis_reduce(dtype, ROWS, WIDE_FOLD, ScalarOp::Minimum);
    assert!(
        folds_as_tree(&bound, NumericPolicy::llama_relaxed()),
        "the case pins the cooperative form"
    );
    pin("tree_fold_min", &bound, NumericPolicy::llama_relaxed());
}

#[test]
fn metal_reduce_kernel_text_is_pinned_for_tree_fold_product() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = last_axis_reduce(dtype, ROWS, WIDE_FOLD, ScalarOp::Multiply);
    assert!(
        folds_as_tree(&bound, NumericPolicy::llama_relaxed()),
        "the case pins the cooperative form"
    );
    pin("tree_fold_product", &bound, NumericPolicy::llama_relaxed());
}

#[test]
fn metal_reduce_kernel_text_is_pinned_for_a_narrow_accumulator_tree_fold() {
    let dtype = narrow_tanh_op(NumericFormat::every(), elementwise_tanh_op(1).dtype).dtype;
    let bound = last_axis_reduce(dtype, ROWS, WIDE_FOLD, ScalarOp::Maximum);
    assert!(
        folds_as_tree(&bound, NumericPolicy::llama_relaxed()),
        "the case pins the cooperative form"
    );
    let source = pin(
        "tree_fold_max_narrow",
        &bound,
        NumericPolicy::llama_relaxed(),
    );
    assert!(
        !source.contains("accumulator = -INFINITY;"),
        "the seed is spelled in the accumulator's own row"
    );
}

#[test]
fn metal_reduce_kernel_text_is_pinned_for_dense_product_reduce() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = dense_product_reduce(dtype, ROWS, SMALL_FOLD, 3);
    pin("dense_product_reduce", &bound, NumericPolicy::default());
}

#[test]
fn metal_reduce_kernel_text_is_pinned_for_packed_weight_product_at_one_token() {
    let dtype = elementwise_tanh_op(1).dtype;
    let format = super_block_format(NumericFormat::every()).expect("a super block format exists");
    let bound = packed_weight_product(dtype, ROWS, WIDE_FOLD, format);
    pin(
        "packed_weight_product",
        &bound,
        NumericPolicy::llama_relaxed(),
    );
}

#[test]
fn metal_reduce_kernel_text_is_pinned_for_bias_epilogue() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = row_sum_with_bias_epilogue(dtype, ROWS, SMALL_FOLD);
    pin("bias_epilogue", &bound, NumericPolicy::default());
}

#[test]
fn metal_reduce_kernel_text_is_pinned_for_single_output() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = single_output_sum(dtype, WIDE_FOLD);
    pin("single_output", &bound, NumericPolicy::default());
}

#[test]
fn metal_reduce_kernel_text_is_pinned_for_gathered_operand() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = gathered_row_sum(dtype, 50_000, SMALL_FOLD, ROWS);
    pin("gathered_operand", &bound, NumericPolicy::default());
}

#[test]
fn metal_reduce_kernel_text_is_pinned_for_rank_one_gathered_cooperative_fold() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = gathered_row_sum(dtype, 50_000, GATHERED_FOLD, ROWS);
    assert!(
        folds_as_tree(&bound, NumericPolicy::llama_relaxed()),
        "the case pins the cooperative form"
    );
    let source = pin(
        "gathered_cooperative_fold",
        &bound,
        NumericPolicy::llama_relaxed(),
    );
    assert!(
        source.contains("walk0") && source.contains("advance0"),
        "the rank-1 walk renders the gathered operand"
    );
}

#[test]
fn a_synthetic_over_reach_gathered_rank_one_fold_keeps_the_64_bit_walk() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = gathered_row_sum(dtype, OVER_REACH_VOCAB, GATHERED_FOLD, ROWS);
    assert!(
        folds_as_tree(&bound, NumericPolicy::llama_relaxed()),
        "the case reaches the cooperative form"
    );
    assert!(
        !lowered(
            &bound,
            NumericPolicy::llama_relaxed(),
            &EmitKnobs::default()
        )
        .reduce_unit_stride,
        "lower declines the 32-bit walk past 2^30 reach"
    );
    let kernel = emit_with_knobs(
        &bound,
        NumericPolicy::llama_relaxed(),
        &EmitKnobs::default(),
    )
    .expect("the reduce renders");
    assert!(
        !kernel.source.contains("walk0"),
        "no 32-bit walk past the reach proof"
    );
    assert!(
        kernel.source.contains("long r = (long)lane"),
        "the 64-bit general walk renders"
    );
}

#[test]
fn metal_reduce_kernel_text_is_pinned_for_rank_one_packed_flat_block_cooperative_fold() {
    let dtype = elementwise_tanh_op(1).dtype;
    let formats: Vec<NumericFormat> = NumericFormat::every()
        .filter(|format| {
            matches!(format, NumericFormat::Block(_))
                && format.packed_elements() == FLAT_BLOCK_ELEMENTS
        })
        .collect();
    assert!(!formats.is_empty(), "the iteration visited no block format");
    let mut pinned = 0;
    for format in formats {
        let token = format.name().expect("a named block format has a name");
        let bound = packed_weight_product(dtype, ROWS, FLAT_BLOCK_RUN_FOLD, format);
        let lowered_bound = lowered(
            &bound,
            NumericPolicy::llama_relaxed(),
            &EmitKnobs::default(),
        );
        let row_blocked = packed_row_block(
            &lowered_bound,
            &lowered_bound.operand_formats().collect::<Vec<_>>(),
            &EmitKnobs::default(),
        )
        .is_some();
        if row_blocked {
            continue;
        }
        pinned += 1;
        assert!(
            folds_as_tree(&bound, NumericPolicy::llama_relaxed()),
            "{token} pins the cooperative form"
        );
        let source = pin(
            &format!("packed_flat_block_cooperative_fold_{token}"),
            &bound,
            NumericPolicy::llama_relaxed(),
        );
        assert!(
            source.contains("walk0") && source.contains("advance0") && source.contains("walk1"),
            "{token}: the rank-1 walk renders the packed and the activation operand"
        );
        assert!(
            !source.contains("q4k_header"),
            "{token}: the Q4K super-block tiled arm is not the one pinned"
        );
    }
    assert!(
        pinned > 0,
        "no block format reached the generic cooperative arm"
    );
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn the_narrow_accumulator_cooperative_max_matches_the_cpu_on_the_device() {
    use proxima_numeric::DType;
    use proxima_tensor::test_support::Lcg;
    use proxima_tensor::{
        Extent, IndexMap, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, append, evaluate,
        projection,
    };

    fn max_program(dtype: DType) -> (Vec<Op>, NodeId) {
        let mut program = Vec::new();
        let input = append(
            &mut program,
            Op::Input {
                dtype,
                shape: vec![Extent::Static(ROWS), Extent::Static(WIDE_FOLD)],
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

    let wide = elementwise_tanh_op(1).dtype;
    let narrow = narrow_tanh_op(NumericFormat::every(), wide).dtype;
    let mut lcg = Lcg(29);
    let data: Vec<_> = (0..ROWS * WIDE_FOLD)
        .map(|_| lcg.next_unit() * 8.0 - 4.0)
        .collect();
    let (wide_program, wide_reduced) = max_program(wide);
    let cpu = evaluate(&wide_program, &[], &[&data], &[wide_reduced]).expect("the cpu max");
    let (program, reduced) = max_program(narrow);
    let blocks = [QuantizedBlock::from(&data[..])];
    let plan = crate::plan(
        &program,
        &[],
        &blocks,
        &[reduced],
        NumericPolicy::llama_relaxed(),
    )
    .expect("metal plans the narrow max");
    let run = crate::execute_plan(&plan, &blocks).expect("metal runs the narrow max");
    assert_eq!(run.root().len(), ROWS as usize, "one maximum per row");
    for (row, (got, want)) in run.root().iter().zip(cpu.root()).enumerate() {
        assert!(got.is_finite(), "row {row}: metal produced {got}");
        assert!(
            (got - want).abs() <= want.abs() * 2.0e-3 + 1.0e-3,
            "row {row}: metal {got} disagrees with the cpu {want}"
        );
    }
}
