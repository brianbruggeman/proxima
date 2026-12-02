//! The WGSL leaf kernel text, pinned at the public emit entry before `render::leaf` replaces
//! `render_iota` and `render_constant`. The recorded files in `src/wgsl_leaf_golden/` are what that
//! body must reproduce for WGSL. Set `PROXIMA_WRITE_WGSL_LEAF_GOLDEN` to re-record them.

use proxima_numeric::DType;

use crate::leaf_golden_cases_tests::assert_leaf_goldens;
use crate::wgsl::{WgslCaps, emit_wgsl};

const WRITE_VAR: &str = "PROXIMA_WRITE_WGSL_LEAF_GOLDEN";

#[test]
fn wgsl_leaf_kernel_text_is_pinned_for_every_case() {
    let caps = WgslCaps {
        shader_f16: true,
        ..WgslCaps::default()
    };
    let compared = assert_leaf_goldens(
        WRITE_VAR,
        "wgsl_leaf_golden",
        "wgsl",
        DType::FLOAT16,
        |case| {
            emit_wgsl(&case.bound, caps)
                .expect("the leaf renders")
                .source
        },
    );
    assert_eq!(compared, 7, "every leaf case was compared");
}
