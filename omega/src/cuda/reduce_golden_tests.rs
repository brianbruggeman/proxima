//! The CUDA reduce kernel text, pinned at the lowered emit path (`emit_cuda_with_policy` lowers under
//! CUDA's own facts first) before the reduce family moves onto one shared `render::reduce` body. The
//! recorded files in `src/cuda_reduce_golden/` are what that body must reproduce for CUDA. Set
//! `PROXIMA_WRITE_CUDA_REDUCE_GOLDEN` to re-record them. The scan case is a single outer line;
//! the multi-line restart is pinned by `metal_scan_parity` against the CPU oracle.

use std::path::Path;

use proxima_numeric::{NumericFormat, NumericPolicy};
use proxima_tensor::{BoundOp, ScalarOp};

use super::tests::{elementwise_tanh_op, gathered_reduce_op, matmul_reduce_op, stacked_expert_op};
use super::*;
use crate::fixture_format::reading_packed;
use crate::reduce_golden_cases_tests::{
    ROWS, WIDE_FOLD, assert_golden, dense_product_reduce, gathered_row_sum, last_axis_reduce,
    middle_axis_sum, packed_weight_product, prefix_scan, row_sum_with_bias_epilogue,
    single_output_sum, super_block_format,
};

const WRITE_VAR: &str = "PROXIMA_WRITE_CUDA_REDUCE_GOLDEN";
const SMALL_FOLD: u32 = 8;

fn pin(name: &str, bound: &BoundOp, policy: NumericPolicy) {
    let kernel = emit_cuda_with_policy(bound, policy).expect("the reduce renders");
    let path = format!(
        "{}/src/cuda_reduce_golden/{name}.cu",
        env!("CARGO_MANIFEST_DIR")
    );
    assert_golden(WRITE_VAR, &path, name, &kernel.source);
}

fn folds_as_tree(bound: &BoundOp, policy: NumericPolicy) -> bool {
    lowered(bound, policy, &executes(&Target::CUDA)).reduce_folds_as_tree
}

#[test]
fn cuda_reduce_kernel_text_is_pinned_for_serial_last_axis_sum() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = last_axis_reduce(dtype, ROWS, SMALL_FOLD, ScalarOp::Add);
    assert!(!folds_as_tree(&bound, NumericPolicy::default()));
    pin("serial_last_axis_sum", &bound, NumericPolicy::default());
}

#[test]
fn cuda_reduce_kernel_text_is_pinned_for_middle_axis_sum() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = middle_axis_sum(dtype, ROWS, SMALL_FOLD, 3);
    pin("middle_axis_sum", &bound, NumericPolicy::default());
}

#[test]
fn cuda_reduce_kernel_text_is_pinned_for_max() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = last_axis_reduce(dtype, ROWS, SMALL_FOLD, ScalarOp::Maximum);
    pin("max", &bound, NumericPolicy::default());
}

#[test]
fn cuda_reduce_kernel_text_is_pinned_for_single_line_scan() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = prefix_scan(dtype, 16);
    pin("single_line_scan", &bound, NumericPolicy::default());
}

#[test]
fn cuda_reduce_kernel_text_is_pinned_for_tree_fold() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = last_axis_reduce(dtype, ROWS, WIDE_FOLD, ScalarOp::Add);
    assert!(
        folds_as_tree(&bound, NumericPolicy::llama_relaxed()),
        "the case pins the cooperative form"
    );
    pin("tree_fold", &bound, NumericPolicy::llama_relaxed());
}

#[test]
fn cuda_reduce_kernel_text_is_pinned_for_dense_product_reduce() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = dense_product_reduce(dtype, ROWS, SMALL_FOLD, 3);
    pin("dense_product_reduce", &bound, NumericPolicy::default());
}

#[test]
fn cuda_reduce_kernel_text_is_pinned_for_packed_weight_product_at_one_token() {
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
fn cuda_reduce_kernel_text_is_pinned_for_bias_epilogue() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = row_sum_with_bias_epilogue(dtype, ROWS, SMALL_FOLD);
    pin("bias_epilogue", &bound, NumericPolicy::default());
}

#[test]
fn cuda_reduce_kernel_text_is_pinned_for_single_output() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = single_output_sum(dtype, WIDE_FOLD);
    pin("single_output", &bound, NumericPolicy::default());
}

#[test]
fn cuda_reduce_kernel_text_is_pinned_for_gathered_operand() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = gathered_row_sum(dtype, 50_000, SMALL_FOLD, ROWS);
    pin("gathered_operand", &bound, NumericPolicy::default());
}

fn pin_lean_fold(name: &str, bound: &BoundOp) {
    pin(name, bound, NumericPolicy::llama_relaxed());
}

/// every codec with a recorded golden, paired with that golden's name; `name_of` spells the name
/// from the codec's lowercase name
fn recorded_codecs(name_of: impl Fn(&str) -> String) -> Vec<(Codec, String)> {
    Codec::every()
        .filter_map(|codec| {
            let name = name_of(&format!("{codec:?}").to_lowercase());
            let path = format!(
                "{}/src/cuda_reduce_golden/{name}.cu",
                env!("CARGO_MANIFEST_DIR")
            );
            Path::new(&path).exists().then_some((codec, name))
        })
        .collect()
}

#[test]
fn cuda_reduce_kernel_text_is_pinned_for_every_recorded_gathered_lean_fold() {
    let recorded = recorded_codecs(|codec| format!("lean_fold_{codec}_gathered"));
    assert!(!recorded.is_empty(), "no gathered lean fold is recorded");
    for (codec, name) in recorded {
        let bound = gathered_reduce_op(16, 64, 4, false);
        let bound = reading_packed(bound.clone(), bound.operands()[0].0, codec);
        pin_lean_fold(&name, &bound);
    }
}

#[test]
fn cuda_reduce_kernel_text_is_pinned_for_every_recorded_ungathered_lean_fold() {
    let recorded = recorded_codecs(|codec| format!("lean_fold_{codec}_ungathered"));
    assert!(!recorded.is_empty(), "no ungathered lean fold is recorded");
    for (codec, name) in recorded {
        let bound = matmul_reduce_op(4, 256, ScalarOp::Add);
        let bound = reading_packed(bound.clone(), bound.operands()[0].0, codec);
        pin_lean_fold(&name, &bound);
    }
}

#[test]
fn cuda_reduce_kernel_text_is_pinned_for_a_route_compacted_grouped_product() {
    let recorded = recorded_codecs(|codec| format!("grouped_route_compaction_{codec}"));
    assert!(
        !recorded.is_empty(),
        "no route compacted product is recorded"
    );
    let experts = 8;
    let slots = u32::try_from(crate::sized::CUDA_GROUPED_CONTRACTION_MIN_TOKENS)
        .expect("minimum fits")
        * experts
        + 8;
    for (codec, name) in recorded {
        let bound = stacked_expert_op(experts, 128, 512, slots);
        let bound = reading_packed(bound.clone(), bound.operands()[0].0, codec);
        let policy = NumericPolicy::llama_relaxed().with_input_rounding(true);
        let kernel = emit_cuda_with_policy(&bound, policy).expect("the grouped product renders");
        assert!(
            kernel.route_compaction_words > 0,
            "the kernel is route compacted"
        );
        assert!(
            kernel
                .source
                .contains("unsigned int* __restrict__ fault,\n    const unsigned int* __restrict__ route_compaction\n"),
            "the route list parameter follows the fault record in the head"
        );
        pin(&name, &bound, policy);
    }
}
