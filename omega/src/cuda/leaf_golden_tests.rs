//! The CUDA leaf kernel text, pinned at the public emit entry before `render::leaf` replaces
//! `render_leaf`. The recorded files in `src/cuda_leaf_golden/` are what that body must reproduce
//! for CUDA. Set `PROXIMA_WRITE_CUDA_LEAF_GOLDEN` to re-record them.

use proxima_numeric::DType;

use super::*;
use crate::leaf_golden_cases_tests::assert_leaf_goldens;

const WRITE_VAR: &str = "PROXIMA_WRITE_CUDA_LEAF_GOLDEN";

#[test]
fn cuda_leaf_kernel_text_is_pinned_for_every_case() {
    let compared = assert_leaf_goldens(
        WRITE_VAR,
        "cuda_leaf_golden",
        "cu",
        DType::FLOAT16,
        |case| emit_cuda(&case.bound).expect("the leaf renders").source,
    );
    assert_eq!(compared, 7, "every leaf case was compared");
}
