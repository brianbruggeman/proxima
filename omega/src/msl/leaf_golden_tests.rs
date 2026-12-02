//! The Metal leaf kernel text, pinned at the public emit entry before `render::leaf` replaces
//! `render_iota` and `render_constant`. The recorded files in `src/msl_leaf_golden/` are what that
//! body must reproduce for Metal. Set `PROXIMA_WRITE_MSL_LEAF_GOLDEN` to re-record them.

use proxima_numeric::{DType, NumericPolicy};

use super::*;
use crate::leaf_golden_cases_tests::assert_leaf_goldens;

const WRITE_VAR: &str = "PROXIMA_WRITE_MSL_LEAF_GOLDEN";

#[test]
fn metal_leaf_kernel_text_is_pinned_for_every_case() {
    let compared = assert_leaf_goldens(
        WRITE_VAR,
        "msl_leaf_golden",
        "msl",
        DType::FLOAT16,
        |case| {
            emit_with_knobs(&case.bound, NumericPolicy::default(), &EmitKnobs::default())
                .expect("the leaf renders")
                .source
        },
    );
    assert_eq!(compared, 7, "every leaf case was compared");
}
