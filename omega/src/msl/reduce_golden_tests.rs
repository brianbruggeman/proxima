//! The Metal reduce kernel text, pinned at the lowered emit path (`lower` under Metal's facts, then
//! `emit_with_knobs`) before the reduce family moves onto one shared `render::reduce` body. The
//! recorded files in `src/msl_reduce_golden/` are what that body must reproduce for Metal. Set
//! `PROXIMA_WRITE_MSL_REDUCE_GOLDEN` to re-record them. Metal's scan text is not
//! pinned: `render::scan` is the one scan body CUDA and WGSL pin, and the `metal_scan_parity` test
//! holds it to the CPU oracle's carried accumulator.

use proxima_numeric::{NumericFormat, NumericPolicy};
use proxima_tensor::{BoundOp, ScalarOp};

use super::tests::elementwise_tanh_op;
use super::*;
use crate::reduce_golden_cases_tests::{
    ROWS, WIDE_FOLD, assert_golden, dense_product_reduce, gathered_row_sum, last_axis_reduce,
    middle_axis_sum, packed_weight_product, row_sum_with_bias_epilogue, single_output_sum,
    super_block_format,
};

const WRITE_VAR: &str = "PROXIMA_WRITE_MSL_REDUCE_GOLDEN";
const SMALL_FOLD: u32 = 8;

fn pin(name: &str, bound: &BoundOp, policy: NumericPolicy) {
    let kernel = emit_with_knobs(bound, policy, &EmitKnobs::default()).expect("the reduce renders");
    let path = format!(
        "{}/src/msl_reduce_golden/{name}.msl",
        env!("CARGO_MANIFEST_DIR")
    );
    assert_golden(WRITE_VAR, &path, name, &kernel.source);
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
