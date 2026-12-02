//! The leaf programs the per-backend leaf goldens (`src/{cuda,wgsl,msl}_leaf_golden/`) pin. Iota and
//! Constant render one thread per element on every backend, so the same bound ops are comparable
//! across Metal, CUDA and WGSL, and the text a shared `render::leaf` body must reproduce is the text
//! recorded here. Set `PROXIMA_WRITE_MSL_LEAF_GOLDEN`, `PROXIMA_WRITE_CUDA_LEAF_GOLDEN` or
//! `PROXIMA_WRITE_WGSL_LEAF_GOLDEN` to re-record one backend's files.

use alloc::vec;
use alloc::vec::Vec;

use proxima_numeric::{DType, NumericPolicy};
use proxima_tensor::{BoundOp, Extent, NodeId, Op, bind, infer};

use crate::reduce_golden_cases_tests::assert_golden;

const EXTENT: u32 = 6;
const FINITE: f32 = 0.5;

pub(crate) struct LeafCase {
    pub(crate) name: &'static str,
    pub(crate) bound: BoundOp,
}

fn bind_leaf(leaf: Op) -> BoundOp {
    let program = vec![leaf];
    let shapes = infer(&program, &[]).expect("leaf shape inference succeeds");
    bind(&program, &shapes, &[NodeId(0)], NumericPolicy::default())
        .expect("leaf binding succeeds")
        .into_iter()
        .next()
        .expect("one leaf bound op")
}

fn iota(dtype: DType) -> BoundOp {
    bind_leaf(Op::Iota {
        dtype,
        extent: Extent::Static(EXTENT),
    })
}

fn constant(dtype: DType, value: f32) -> BoundOp {
    bind_leaf(Op::Constant {
        dtype,
        shape: vec![Extent::Static(EXTENT)],
        value,
    })
}

/// the leaf cases every backend pins, the non-f32 ones at `narrow`, a dtype the backend accepts for leaves
pub(crate) fn leaf_cases(narrow: DType) -> Vec<LeafCase> {
    let wide = DType::FLOAT32;
    let case = |name, bound| LeafCase { name, bound };
    vec![
        case("iota_f32", iota(wide)),
        case("constant_finite_f32", constant(wide, FINITE)),
        case("constant_nan_f32", constant(wide, f32::NAN)),
        case("constant_infinity_f32", constant(wide, f32::INFINITY)),
        case(
            "constant_negative_infinity_f32",
            constant(wide, f32::NEG_INFINITY),
        ),
        case("iota_narrow", iota(narrow)),
        case("constant_finite_narrow", constant(narrow, FINITE)),
    ]
}

/// pins every case's rendered text under `directory`, returning how many were compared
pub(crate) fn assert_leaf_goldens(
    write_var: &str,
    directory: &str,
    extension: &str,
    narrow: DType,
    render: impl Fn(&LeafCase) -> String,
) -> usize {
    let cases = leaf_cases(narrow);
    for case in &cases {
        let path = format!(
            "{}/src/{directory}/{}.{extension}",
            env!("CARGO_MANIFEST_DIR"),
            case.name
        );
        assert_golden(write_var, &path, case.name, &render(case));
    }
    cases.len()
}
