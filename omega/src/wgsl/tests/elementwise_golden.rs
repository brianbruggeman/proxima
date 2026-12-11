use alloc::vec;
use alloc::vec::Vec;

use proxima_tensor::{
    AxisTerm, BoundOp, Extent, IndexMap, NodeId, Op, ScalarOp, append, bind, infer, map,
};

use proxima_numeric::DType;
use proxima_numeric::float_layout::{NAMED_LAYOUTS, SignEncoding};

use super::{elementwise_tanh_op, half_op_over, narrow_caps, reading_q4k};
use crate::backend::wgpu::dialect::WORD_BITS;
use crate::error::EmitError;
use crate::wgsl::{WgslCaps, emit_wgsl};

fn bind_last(program: &[Op]) -> BoundOp {
    let shapes = infer(program, &[]).expect("infer succeeds");
    bind(
        program,
        &shapes,
        &[NodeId((program.len() - 1) as u32)],
        proxima_numeric::NumericPolicy::default(),
    )
    .expect("bind succeeds")
    .into_iter()
    .next()
    .expect("one bound op")
}

fn elementwise_golden_program(shape: Vec<u32>, body: ScalarOp, maps: Vec<Vec<u16>>) -> BoundOp {
    let dtype = elementwise_tanh_op(1).dtype;
    let rank = shape.len() as u16;
    let mut program = Vec::new();
    let operands = maps
        .iter()
        .map(|axes| {
            let input = append(
                &mut program,
                Op::Input {
                    dtype,
                    shape: axes
                        .iter()
                        .map(|axis| Extent::Static(shape[*axis as usize]))
                        .collect(),
                    name: None,
                },
            );
            (input, IndexMap::Affine(map::projection(rank, axes)))
        })
        .collect();
    append(
        &mut program,
        Op::Elementwise {
            dtype,
            body,
            operands,
            name: None,
        },
    );
    bind_last(&program)
}

fn embedding_lookup_op(vocab: u32, dim: u32, seq: u32) -> BoundOp {
    let dtype = elementwise_tanh_op(1).dtype;
    let mut program = Vec::new();
    let table = append(
        &mut program,
        Op::Input {
            dtype,
            shape: vec![Extent::Static(vocab), Extent::Static(dim)],
            name: None,
        },
    );
    let ids = append(
        &mut program,
        Op::Input {
            dtype,
            shape: vec![Extent::Static(seq)],
            name: None,
        },
    );
    let gathered_map = IndexMap::Computed {
        indices: ids,
        index_map: map::projection(2, &[0]),
        base: map::IndexPattern {
            iter_rank: 2,
            axes: vec![
                map::AxisIndex::default(),
                map::AxisIndex {
                    terms: vec![AxisTerm::projection(1)].into(),
                    offset: 0,
                    len: None,
                },
            ],
        },
        gathered_dim: 0,
    };
    append(
        &mut program,
        Op::Elementwise {
            dtype,
            body: ScalarOp::Identity,
            operands: vec![(table, gathered_map)],
            name: None,
        },
    );
    bind_last(&program)
}

/// pins the full elementwise kernel text recorded from the renderer before it moved to
/// `render::elementwise`
fn assert_elementwise_golden(name: &str, source: &str) {
    let path = alloc::format!(
        "{}/src/wgsl_elementwise_golden/{name}.wgsl",
        env!("CARGO_MANIFEST_DIR")
    );
    let recorded = std::fs::read_to_string(&path).expect("the recorded golden exists");
    assert_eq!(source, recorded, "{name} elementwise text drifted");
}

#[test]
fn a_dense_elementwise_kernel_text_is_pinned() {
    let kernel = emit_wgsl(&elementwise_tanh_op(8), WgslCaps::default()).expect("dense emits");
    assert_elementwise_golden("dense", &kernel.source);
}

#[test]
fn a_narrow_elementwise_kernel_text_is_pinned() {
    let narrow = half_op_over(elementwise_tanh_op(1).dtype);
    let kernel = emit_wgsl(&half_op_over(narrow.dtype), narrow_caps()).expect("narrow emits");
    assert_elementwise_golden("narrow", &kernel.source);
}

#[test]
fn a_mixed_operand_dtype_elementwise_kernel_text_is_pinned() {
    let bound = half_op_over(elementwise_tanh_op(1).dtype);
    let kernel = emit_wgsl(&bound, narrow_caps()).expect("mixed emits");
    assert_elementwise_golden("mixed_operand_dtype", &kernel.source);
}

#[test]
fn a_packed_elementwise_kernel_text_is_pinned() {
    let dtype = elementwise_tanh_op(1).dtype;
    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype,
            shape: vec![Extent::Static(256)],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Elementwise {
            dtype,
            body: ScalarOp::Identity,
            operands: vec![(weight, IndexMap::Affine(map::projection(1, &[0])))],
            name: None,
        },
    );
    let packed = reading_q4k(bind_last(&program), weight);
    let kernel = emit_wgsl(&packed, WgslCaps::default()).expect("packed emits");
    assert_elementwise_golden("packed", &kernel.source);
}

#[test]
fn a_gathered_elementwise_kernel_text_is_pinned() {
    let bound = embedding_lookup_op(50_000, 8, 4);
    let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("gathered emits");
    assert_elementwise_golden("gathered", &kernel.source);
}

#[test]
fn a_rank_zero_elementwise_kernel_text_is_pinned() {
    let bound = elementwise_golden_program(vec![], ScalarOp::Tanh, vec![vec![]]);
    let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("rank zero emits");
    assert_elementwise_golden("rank_zero", &kernel.source);
}

#[test]
fn a_transposed_strided_elementwise_kernel_text_is_pinned() {
    let bound = elementwise_golden_program(vec![3, 5], ScalarOp::Add, vec![vec![0, 1], vec![1, 0]]);
    let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("strided emits");
    assert_elementwise_golden("strided_transpose_add", &kernel.source);
}

#[test]
fn a_floor_elementwise_kernel_text_spells_the_dialect_intrinsic() {
    let bound = elementwise_golden_program(vec![4], ScalarOp::Floor, vec![vec![0]]);
    let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("floor emits");
    assert!(kernel.source.contains("floor("), "the kernel names floor");
    assert!(
        !kernel.source.contains("ceil("),
        "the control token must not appear"
    );
}

#[test]
fn a_ceil_elementwise_kernel_text_spells_the_dialect_intrinsic() {
    let bound = elementwise_golden_program(vec![4], ScalarOp::Ceil, vec![vec![0]]);
    let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("ceil emits");
    assert!(kernel.source.contains("ceil("), "the kernel names ceil");
    assert!(
        !kernel.source.contains("floor("),
        "the control token must not appear"
    );
}

#[test]
fn a_round_even_elementwise_kernel_text_spells_the_dialect_intrinsic() {
    let bound = elementwise_golden_program(vec![4], ScalarOp::RoundEven, vec![vec![0]]);
    let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("round_even emits");
    assert!(kernel.source.contains("round("), "the kernel names round");
    assert!(
        !kernel.source.contains("floor("),
        "the control token must not appear"
    );
}

#[test]
fn a_trunc_elementwise_kernel_text_spells_the_dialect_intrinsic() {
    let bound = elementwise_golden_program(vec![4], ScalarOp::Trunc, vec![vec![0]]);
    let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("trunc emits");
    assert!(kernel.source.contains("trunc("), "the kernel names trunc");
    assert!(
        !kernel.source.contains("floor("),
        "the control token must not appear"
    );
}

#[test]
fn a_sin_elementwise_kernel_text_spells_the_dialect_intrinsic() {
    let bound = elementwise_golden_program(vec![4], ScalarOp::Sin, vec![vec![0]]);
    let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("sin emits");
    assert!(kernel.source.contains("sin("), "the kernel names sin");
    assert!(
        !kernel.source.contains("cos("),
        "the control token must not appear"
    );
}

#[test]
fn a_cos_elementwise_kernel_text_spells_the_dialect_intrinsic() {
    let bound = elementwise_golden_program(vec![4], ScalarOp::Cos, vec![vec![0]]);
    let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("cos emits");
    assert!(kernel.source.contains("cos("), "the kernel names cos");
    assert!(
        !kernel.source.contains("sin("),
        "the control token must not appear"
    );
}

#[test]
fn a_tan_elementwise_kernel_text_spells_the_dialect_intrinsic() {
    let bound = elementwise_golden_program(vec![4], ScalarOp::Tan, vec![vec![0]]);
    let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("tan emits");
    assert!(kernel.source.contains("tan("), "the kernel names tan");
    assert!(
        !kernel.source.contains("sin("),
        "the control token must not appear"
    );
}

#[test]
fn an_asin_elementwise_kernel_text_spells_the_dialect_intrinsic() {
    let bound = elementwise_golden_program(vec![4], ScalarOp::Asin, vec![vec![0]]);
    let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("asin emits");
    assert!(kernel.source.contains("asin("), "the kernel names asin");
    assert!(
        !kernel.source.contains("acos("),
        "the control token must not appear"
    );
}

#[test]
fn an_acos_elementwise_kernel_text_spells_the_dialect_intrinsic() {
    let bound = elementwise_golden_program(vec![4], ScalarOp::Acos, vec![vec![0]]);
    let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("acos emits");
    assert!(kernel.source.contains("acos("), "the kernel names acos");
    assert!(
        !kernel.source.contains("asin("),
        "the control token must not appear"
    );
}

#[test]
fn an_atan_elementwise_kernel_text_spells_the_dialect_intrinsic() {
    let bound = elementwise_golden_program(vec![4], ScalarOp::Atan, vec![vec![0]]);
    let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("atan emits");
    assert!(kernel.source.contains("atan("), "the kernel names atan");
    assert!(
        !kernel.source.contains("acos("),
        "the control token must not appear"
    );
}

#[test]
fn a_sinh_elementwise_kernel_text_spells_the_dialect_intrinsic() {
    let bound = elementwise_golden_program(vec![4], ScalarOp::Sinh, vec![vec![0]]);
    let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("sinh emits");
    assert!(kernel.source.contains("sinh("), "the kernel names sinh");
    assert!(
        !kernel.source.contains("atan("),
        "the control token must not appear"
    );
}

#[test]
fn a_cosh_elementwise_kernel_text_spells_the_dialect_intrinsic() {
    let bound = elementwise_golden_program(vec![4], ScalarOp::Cosh, vec![vec![0]]);
    let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("cosh emits");
    assert!(kernel.source.contains("cosh("), "the kernel names cosh");
    assert!(
        !kernel.source.contains("sinh("),
        "the control token must not appear"
    );
}

#[test]
fn an_asinh_elementwise_kernel_text_spells_the_dialect_intrinsic() {
    let bound = elementwise_golden_program(vec![4], ScalarOp::Asinh, vec![vec![0]]);
    let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("asinh emits");
    assert!(kernel.source.contains("asinh("), "the kernel names asinh");
    assert!(
        !kernel.source.contains("acosh("),
        "the control token must not appear"
    );
}

#[test]
fn an_acosh_elementwise_kernel_text_spells_the_dialect_intrinsic() {
    let bound = elementwise_golden_program(vec![4], ScalarOp::Acosh, vec![vec![0]]);
    let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("acosh emits");
    assert!(kernel.source.contains("acosh("), "the kernel names acosh");
    assert!(
        !kernel.source.contains("asinh("),
        "the control token must not appear"
    );
}

#[test]
fn an_atanh_elementwise_kernel_text_spells_the_dialect_intrinsic() {
    let bound = elementwise_golden_program(vec![4], ScalarOp::Atanh, vec![vec![0]]);
    let kernel = emit_wgsl(&bound, WgslCaps::default()).expect("atanh emits");
    assert!(kernel.source.contains("atanh("), "the kernel names atanh");
    assert!(
        !kernel.source.contains("acosh("),
        "the control token must not appear"
    );
}

fn integer_golden_program(body: ScalarOp, dtype: DType) -> BoundOp {
    let mut program = Vec::new();
    let operands = (0..body.arity())
        .map(|_| {
            let input = append(
                &mut program,
                Op::Input {
                    dtype,
                    shape: vec![Extent::Static(4)],
                    name: None,
                },
            );
            (input, IndexMap::Affine(map::projection(1, &[0])))
        })
        .collect();
    append(
        &mut program,
        Op::Elementwise {
            dtype,
            body,
            operands,
            name: None,
        },
    );
    bind_last(&program)
}

#[test]
fn a_bitcast_node_is_refused_naming_its_dtype_over_every_layout_of_the_word_width_and_wider() {
    let mut checked = 0;
    for (layout, _) in NAMED_LAYOUTS
        .iter()
        .filter(|(layout, _)| layout.width() >= WORD_BITS)
    {
        let dtype = DType::Layout(*layout);
        let bound = integer_golden_program(ScalarOp::BitCast, dtype);

        let refused = emit_wgsl(&bound, WgslCaps::default());

        assert!(
            matches!(&refused, Err(EmitError::UnsupportedDType { dtype: named, backend: "wgsl", .. }) if *named == dtype),
            "{layout:?}: {refused:?}"
        );
        checked += 1;
    }
    assert!(checked > 1, "no layout was checked: N={checked}");
}

#[test]
fn a_bitwise_node_is_refused_naming_its_dtype_over_every_integer_layout_the_word_holds() {
    let mut checked = 0;
    let mut signs = Vec::new();
    for (layout, _) in NAMED_LAYOUTS
        .iter()
        .filter(|(layout, _)| layout.is_integer() && layout.width() <= WORD_BITS)
    {
        let dtype = DType::Layout(*layout);
        for body in [ScalarOp::And, ScalarOp::ShiftLeft] {
            let bound = integer_golden_program(body, dtype);

            let refused = emit_wgsl(&bound, WgslCaps::default());

            assert!(
                matches!(&refused, Err(EmitError::UnsupportedDType { dtype: named, backend: "wgsl", .. }) if *named == dtype),
                "{layout:?} {body:?}: {refused:?}"
            );
            checked += 1;
        }
        if !signs.contains(&layout.sign) {
            signs.push(layout.sign);
        }
    }
    assert!(checked > 0, "no integer layout was checked: N={checked}");
    assert!(signs.contains(&SignEncoding::TwosComplement));
    assert!(
        signs.contains(&SignEncoding::Absent),
        "the set covers both sign encodings"
    );
}
