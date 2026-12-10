//! The Metal elementwise kernel text, pinned at the `render_elementwise` layer over the lowered op,
//! before it moves onto the shared `render::elementwise` body. The ten recorded files in
//! `src/msl_elementwise_golden/` are what that body must reproduce for Metal. Set
//! `PROXIMA_WRITE_MSL_ELEMENTWISE_GOLDEN` to re-record them.

use alloc::vec;
use alloc::vec::Vec;

use proxima_numeric::{DType, NumericFormat};
use proxima_tensor::spec::RopePairing;
use proxima_tensor::{BoundOp, Extent, IndexMap, NodeId, Op, ScalarOp, append, infer, map};

use super::tests::{broadcast_over_trailing_axes, elementwise_tanh_op, embedding_lookup_op};
use super::twin_elementwise_tests::{PAIRS, twin_kernel};
use super::*;
use crate::fixture_format::reading_packed;
use crate::lowering::OperandDtypes;

const WRITE_VAR: &str = "PROXIMA_WRITE_MSL_ELEMENTWISE_GOLDEN";
const ENTRY: &str = "pinned_elementwise";
const SUPER_BLOCK_ELEMENTS: u16 = 256;
const WIDE_EXTENT: u32 = 65_536;

fn golden_path(name: &str) -> String {
    format!(
        "{}/src/msl_elementwise_golden/{name}.msl",
        env!("CARGO_MANIFEST_DIR")
    )
}

fn render_pinned(op: &BoundOp, knobs: &EmitKnobs) -> String {
    let lowered_op = lowered(op, NumericPolicy::default(), knobs);
    let quantized = lowered_op.operand_formats().collect::<Vec<_>>();
    render_elementwise(&lowered_op, ENTRY, &quantized, knobs).expect("the elementwise op renders")
}

fn assert_pinned(name: &str, op: &BoundOp, knobs: &EmitKnobs) {
    let rendered = render_pinned(op, knobs);
    let path = golden_path(name);
    if std::env::var_os(WRITE_VAR).is_some() {
        let directory = std::path::Path::new(&path)
            .parent()
            .expect("a golden path has a directory");
        std::fs::create_dir_all(directory).expect("create the golden directory");
        std::fs::write(&path, &rendered).expect("write the golden");
        return;
    }
    let recorded = std::fs::read_to_string(&path).expect("the recorded golden exists");
    assert_eq!(rendered, recorded, "{name} elementwise text drifted");
}

fn bind_last(program: &[Op]) -> BoundOp {
    let shapes = infer(program, &[]).expect("infer succeeds");
    proxima_tensor::bind(
        program,
        &shapes,
        &[NodeId((program.len() - 1) as u32)],
        NumericPolicy::default(),
    )
    .expect("bind succeeds")
    .into_iter()
    .next()
    .expect("one bound op")
}

fn elementwise_program(shape: &[u32], dtype: DType, body: ScalarOp, maps: &[Vec<u16>]) -> BoundOp {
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

/// a tanh over the first float dtype of `formats` that Metal stores as a different scalar than
/// `wide`, so the kernel text differs from the wide one
pub(super) fn narrow_tanh_op(formats: impl Iterator<Item = NumericFormat>, wide: DType) -> BoundOp {
    let narrow = formats
        .filter_map(|format| format.to_dtype())
        .find(|dtype| dtype.is_float() && device_scalar_token(*dtype) != device_scalar_token(wide))
        .expect("the named formats include a dtype Metal stores as another scalar");
    elementwise_program(&[4], narrow, ScalarOp::Tanh, &[vec![0]])
}

/// an identity over one block of `format`, its only operand reading the packed leaf
fn packed_identity_op(format: NumericFormat, dtype: DType) -> BoundOp {
    let bound = elementwise_program(
        &[u32::from(format.packed_elements())],
        dtype,
        ScalarOp::Identity,
        &[vec![0]],
    );
    let weight = bound.operands()[0].0;
    reading_packed(bound, weight, format)
}

#[test]
fn metal_elementwise_kernel_text_is_pinned_for_dense() {
    assert_pinned("dense", &elementwise_tanh_op(8), &EmitKnobs::default());
}

#[test]
fn metal_elementwise_kernel_text_is_pinned_for_narrow() {
    let bound = narrow_tanh_op(NumericFormat::every(), elementwise_tanh_op(1).dtype);
    assert_pinned("narrow", &bound, &EmitKnobs::default());
}

#[test]
fn metal_elementwise_kernel_text_is_pinned_for_mixed_operand_dtype() {
    let wide = elementwise_tanh_op(1).dtype;
    let bound = narrow_tanh_op(NumericFormat::every(), wide);
    let producer = bound.operands()[0].0;
    let knobs = EmitKnobs::default().with_operand_dtypes(OperandDtypes::from([(producer, wide)]));
    assert_pinned("mixed_operand_dtype", &bound, &knobs);
}

#[test]
fn metal_elementwise_kernel_text_is_pinned_for_packed() {
    let format = NumericFormat::every()
        .find(|format| {
            matches!(format, NumericFormat::Block(_))
                && format.packed_elements() == SUPER_BLOCK_ELEMENTS
        })
        .expect("a 256-element block format exists");
    let bound = packed_identity_op(format, elementwise_tanh_op(1).dtype);
    assert_pinned("packed", &bound, &EmitKnobs::default());
}

#[test]
fn metal_elementwise_kernel_text_is_pinned_for_gathered() {
    let bound = embedding_lookup_op(50_000, 8, 4);
    assert_pinned("gathered", &bound, &EmitKnobs::default());
}

#[test]
fn metal_elementwise_kernel_text_is_pinned_for_rank_zero() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = elementwise_program(&[], dtype, ScalarOp::Tanh, &[vec![]]);
    assert_pinned("rank_zero", &bound, &EmitKnobs::default());
}

#[test]
fn metal_elementwise_kernel_text_is_pinned_for_strided_transpose_add() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = elementwise_program(&[3, 5], dtype, ScalarOp::Add, &[vec![0, 1], vec![1, 0]]);
    assert_pinned("strided_transpose_add", &bound, &EmitKnobs::default());
}

#[test]
fn metal_elementwise_kernel_text_is_pinned_for_twin_pair() {
    let (twin, _) = twin_kernel(8, RopePairing::SplitHalf { pairs: PAIRS });
    assert_pinned("twin_pair", &twin, &EmitKnobs::default());
}

#[test]
fn metal_elementwise_kernel_text_is_pinned_for_reciprocal_divmod() {
    let bound = broadcast_over_trailing_axes(64);
    let rendered = render_pinned(&bound, &EmitKnobs::default());
    assert!(
        rendered.contains("divmod_reciprocal("),
        "the case pins the reciprocal walk"
    );
    assert_pinned("reciprocal_divmod", &bound, &EmitKnobs::default());
}

#[test]
fn metal_elementwise_kernel_text_is_pinned_for_wide_coordinate() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = elementwise_program(
        &[WIDE_EXTENT, WIDE_EXTENT],
        dtype,
        ScalarOp::Add,
        &[vec![0, 1], vec![1, 0]],
    );
    let rendered = render_pinned(&bound, &EmitKnobs::default());
    assert!(
        rendered.contains("ulong coord["),
        "the case pins the ulong coordinate walk"
    );
    assert_pinned("wide_coordinate", &bound, &EmitKnobs::default());
}

fn pinned_ops() -> Vec<BoundOp> {
    let dtype = elementwise_tanh_op(1).dtype;
    let narrow = narrow_tanh_op(NumericFormat::every(), dtype);
    let block_format = NumericFormat::every()
        .find(|format| {
            matches!(format, NumericFormat::Block(_))
                && format.packed_elements() == SUPER_BLOCK_ELEMENTS
        })
        .expect("a 256-element block format exists");
    vec![
        elementwise_tanh_op(8),
        narrow.clone(),
        narrow,
        packed_identity_op(block_format, dtype),
        embedding_lookup_op(50_000, 8, 4),
        elementwise_program(&[], dtype, ScalarOp::Tanh, &[vec![]]),
        elementwise_program(&[3, 5], dtype, ScalarOp::Add, &[vec![0, 1], vec![1, 0]]),
        twin_kernel(8, RopePairing::SplitHalf { pairs: PAIRS }).0,
        broadcast_over_trailing_axes(64),
        elementwise_program(
            &[WIDE_EXTENT, WIDE_EXTENT],
            dtype,
            ScalarOp::Add,
            &[vec![0, 1], vec![1, 0]],
        ),
    ]
}

#[test]
fn lower_plans_the_ten_pinned_ops_as_metal_decided_them() {
    let ops = pinned_ops();

    let planned: usize = ops
        .iter()
        .map(crate::lowering::tests::elementwise_plan::assert_plan_matches_the_metal_reference)
        .sum();

    assert_eq!(ops.len(), 10);
    assert_eq!(
        planned, 10,
        "every pinned op is an elementwise op the plan covers"
    );
}

#[test]
fn metal_elementwise_kernel_text_spells_floor_through_the_dialect() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = elementwise_program(&[4], dtype, ScalarOp::Floor, &[vec![0]]);
    let rendered = render_pinned(&bound, &EmitKnobs::default());
    assert!(rendered.contains("floor("), "the kernel names floor");
    assert!(
        !rendered.contains("ceil("),
        "the control token must not appear: {rendered}"
    );
}

#[test]
fn metal_elementwise_kernel_text_spells_ceil_through_the_dialect() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = elementwise_program(&[4], dtype, ScalarOp::Ceil, &[vec![0]]);
    let rendered = render_pinned(&bound, &EmitKnobs::default());
    assert!(rendered.contains("ceil("), "the kernel names ceil");
    assert!(
        !rendered.contains("floor("),
        "the control token must not appear: {rendered}"
    );
}

#[test]
fn metal_elementwise_kernel_text_spells_round_even_through_the_dialect() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = elementwise_program(&[4], dtype, ScalarOp::RoundEven, &[vec![0]]);
    let rendered = render_pinned(&bound, &EmitKnobs::default());
    assert!(rendered.contains("rint("), "the kernel names rint");
    assert!(
        !rendered.contains("floor("),
        "the control token must not appear: {rendered}"
    );
}

#[test]
fn metal_elementwise_kernel_text_spells_trunc_through_the_dialect() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = elementwise_program(&[4], dtype, ScalarOp::Trunc, &[vec![0]]);
    let rendered = render_pinned(&bound, &EmitKnobs::default());
    assert!(rendered.contains("trunc("), "the kernel names trunc");
    assert!(
        !rendered.contains("floor("),
        "the control token must not appear: {rendered}"
    );
}

#[test]
fn metal_elementwise_kernel_text_spells_sin_through_the_dialect() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = elementwise_program(&[4], dtype, ScalarOp::Sin, &[vec![0]]);
    let rendered = render_pinned(&bound, &EmitKnobs::default());
    assert!(rendered.contains("sin("), "the kernel names sin");
    assert!(
        !rendered.contains("cos("),
        "the control token must not appear: {rendered}"
    );
}

#[test]
fn metal_elementwise_kernel_text_spells_cos_through_the_dialect() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = elementwise_program(&[4], dtype, ScalarOp::Cos, &[vec![0]]);
    let rendered = render_pinned(&bound, &EmitKnobs::default());
    assert!(rendered.contains("cos("), "the kernel names cos");
    assert!(
        !rendered.contains("sin("),
        "the control token must not appear: {rendered}"
    );
}

#[test]
fn metal_elementwise_kernel_text_spells_tan_through_the_dialect() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = elementwise_program(&[4], dtype, ScalarOp::Tan, &[vec![0]]);
    let rendered = render_pinned(&bound, &EmitKnobs::default());
    assert!(rendered.contains("tan("), "the kernel names tan");
    assert!(
        !rendered.contains("sin("),
        "the control token must not appear: {rendered}"
    );
}

#[test]
fn metal_elementwise_kernel_text_spells_asin_through_the_dialect() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = elementwise_program(&[4], dtype, ScalarOp::Asin, &[vec![0]]);
    let rendered = render_pinned(&bound, &EmitKnobs::default());
    assert!(rendered.contains("asin("), "the kernel names asin");
    assert!(
        !rendered.contains("acos("),
        "the control token must not appear: {rendered}"
    );
}

#[test]
fn metal_elementwise_kernel_text_spells_acos_through_the_dialect() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = elementwise_program(&[4], dtype, ScalarOp::Acos, &[vec![0]]);
    let rendered = render_pinned(&bound, &EmitKnobs::default());
    assert!(rendered.contains("acos("), "the kernel names acos");
    assert!(
        !rendered.contains("asin("),
        "the control token must not appear: {rendered}"
    );
}

#[test]
fn metal_elementwise_kernel_text_spells_atan_through_the_dialect() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = elementwise_program(&[4], dtype, ScalarOp::Atan, &[vec![0]]);
    let rendered = render_pinned(&bound, &EmitKnobs::default());
    assert!(rendered.contains("atan("), "the kernel names atan");
    assert!(
        !rendered.contains("acos("),
        "the control token must not appear: {rendered}"
    );
}

#[test]
fn metal_elementwise_kernel_text_spells_sinh_through_the_dialect() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = elementwise_program(&[4], dtype, ScalarOp::Sinh, &[vec![0]]);
    let rendered = render_pinned(&bound, &EmitKnobs::default());
    assert!(rendered.contains("sinh("), "the kernel names sinh");
    assert!(
        !rendered.contains("atan("),
        "the control token must not appear: {rendered}"
    );
}

#[test]
fn metal_elementwise_kernel_text_spells_cosh_through_the_dialect() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = elementwise_program(&[4], dtype, ScalarOp::Cosh, &[vec![0]]);
    let rendered = render_pinned(&bound, &EmitKnobs::default());
    assert!(rendered.contains("cosh("), "the kernel names cosh");
    assert!(
        !rendered.contains("sinh("),
        "the control token must not appear: {rendered}"
    );
}

#[test]
fn metal_elementwise_kernel_text_spells_asinh_through_the_dialect() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = elementwise_program(&[4], dtype, ScalarOp::Asinh, &[vec![0]]);
    let rendered = render_pinned(&bound, &EmitKnobs::default());
    assert!(rendered.contains("asinh("), "the kernel names asinh");
    assert!(
        !rendered.contains("acosh("),
        "the control token must not appear: {rendered}"
    );
}

#[test]
fn metal_elementwise_kernel_text_spells_acosh_through_the_dialect() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = elementwise_program(&[4], dtype, ScalarOp::Acosh, &[vec![0]]);
    let rendered = render_pinned(&bound, &EmitKnobs::default());
    assert!(rendered.contains("acosh("), "the kernel names acosh");
    assert!(
        !rendered.contains("asinh("),
        "the control token must not appear: {rendered}"
    );
}

#[test]
fn metal_elementwise_kernel_text_spells_atanh_through_the_dialect() {
    let dtype = elementwise_tanh_op(1).dtype;
    let bound = elementwise_program(&[4], dtype, ScalarOp::Atanh, &[vec![0]]);
    let rendered = render_pinned(&bound, &EmitKnobs::default());
    assert!(rendered.contains("atanh("), "the kernel names atanh");
    assert!(
        !rendered.contains("acosh("),
        "the control token must not appear: {rendered}"
    );
}
