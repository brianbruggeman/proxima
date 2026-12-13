#[cfg(feature = "metal")]
use alloc::collections::BTreeSet;
use alloc::vec;
use alloc::vec::Vec;

use crate::epilogue::operand_aliases;
use crate::fixture_format::reading_packed;
#[cfg(feature = "metal")]
use crate::lowering::packed_row::classify_packed_row_block_facts;
#[cfg(feature = "metal-tiled-gemm")]
use crate::lowering::tiled_tile::{dense_batched_contraction_tile_for, tiled_contraction_tile_for};
#[cfg(feature = "metal")]
use crate::lowering::{lone_packed_weight, packed_row_unserved};
use crate::render::{Dialect, HardwareScalar};
use proxima_numeric::DType;
#[cfg(feature = "metal")]
use proxima_numeric::block_layout::BlockLayout;
use proxima_numeric::run_plan::run_admits;
#[cfg(feature = "metal")]
use proxima_tensor::correct_packed_matmul_layouts;
#[cfg(feature = "metal-grouped-gemm")]
use proxima_tensor::spec::{
    Activation, ExpertGatingFunc, MoeFfnSpec, MoeProjectionStrategy, MoeRouter, append_moe_ffn,
    input_leaf, scalar_constant,
};
use proxima_tensor::{
    AxisTerm, Extent, IndexMap, Keep, Op, Reduce, ReduceInit, ScalarOp, TensorError, append, infer,
    map,
};
#[cfg(feature = "metal")]
use proxima_numeric::float_layout::NAMED_LAYOUTS;
#[cfg(feature = "metal")]
use proxima_tensor::{ContractionForm, Executes};
use proxima_tensor::{PackedRowBody, PackedRowReference};

use proxima_numeric::float_layout::FloatLayout;
#[cfg(feature = "metal")]
use proxima_numeric::float_layout::HARDWARE;

use super::dialect::{Msl, operand_read};
use super::*;
use crate::render;

/// `proxima_tensor::bind` followed by [`lower`] under the same policy and Metal's [`executes`]:
/// the classifiers read the reduce schedule `lower` wrote, so every fixture op carries it.
pub(crate) fn bind(
    program: &[Op],
    shapes: &proxima_tensor::Shapes,
    outputs: &[NodeId],
    numeric_policy: NumericPolicy,
) -> Result<Vec<BoundOp>, TensorError> {
    let mut ops = proxima_tensor::bind(program, shapes, outputs, numeric_policy)?;
    lower(&mut ops, numeric_policy, &executes());
    Ok(ops)
}

/// [`reading_packed`] followed by [`lower`] under a granting policy and Metal's [`executes`]: the
/// weight stage is lowered from the stamped format, so a fixture a classifier reads directly
/// carries it as a bind, stamp, then lower sequence gives it (the fixture builders lower before
/// the stamp, when the weight still reads as a plain float).
#[cfg(any(feature = "metal-tiled-gemm", feature = "metal-grouped-gemm"))]
pub(crate) fn reading_packed_lowered(bound: BoundOp, node: NodeId, format: Codec) -> BoundOp {
    let mut ops = [reading_packed(bound, node, format)];
    lower(
        &mut ops,
        NumericPolicy::bit_exact().with_input_rounding(true),
        &executes(),
    );
    let [op] = ops;
    op
}

/// The tiled block `bound` renders as after `lower`, or the shared admission's reason it is not
/// one: the admission runs first so a declined op names its own gate, then the renderer reads the
/// tile `lower` wrote under the same `knobs`.
#[cfg(feature = "metal-tiled-gemm")]
pub(super) fn tiled_block_with_reason(
    bound: &BoundOp,
    quantized: &[Option<Codec>],
    output_axes: &[u16],
    knobs: &EmitKnobs,
) -> Result<TiledGemmBlock, TiledGemmRejection> {
    let low = lowered(bound, NumericPolicy::default(), knobs);
    tiled_contraction_tile_for(&low, &executes_for(knobs))?;
    lowered_tiled_block(&low, quantized, output_axes, knobs)
}

/// The dense batched block the renderer reads for `bound` lowered under `policy` and `knobs`,
/// with the shared admission's own reason when it declines; the dense counterpart of
/// [`tiled_block_with_reason`].
#[cfg(feature = "metal-tiled-gemm")]
pub(super) fn dense_block_with_reason(
    bound: &BoundOp,
    quantized: &[Option<Codec>],
    policy: NumericPolicy,
    output_axes: &[u16],
    knobs: &EmitKnobs,
) -> Result<DenseBatchedGemmBlock, DenseBatchedGemmRejection> {
    let low = lowered(bound, policy, knobs);
    dense_batched_contraction_tile_for(&low, policy, &executes_for(knobs))?;
    lowered_dense_batched_block(&low, quantized, output_axes)
}

/// The last node `program` builds -- what every fixture in this module
/// treats as "the answer" by construction (`proxima_tensor::op`'s own
/// doc: "the last element is the root"). `bind_plain`'s reachability
/// pass (ROW 541, `proxima-tensor/docs/discipline.md`) binds only what
/// `outputs` names, so a fixture that wants its whole constructed chain
/// bound must pass this instead of `&[]` -- an empty `outputs`
/// correctly binds nothing.
fn terminal(program: &[Op]) -> NodeId {
    NodeId((program.len() - 1) as u32)
}

#[test]
fn equal_emits_an_ieee_comparison_so_equal_infinities_match() {
    let source = super::dialect::scalar_op_expr(ScalarOp::Equal, &["a", "b"]);

    assert_eq!(source, "((a == b) ? 1.0f : 0.0f)");
}

#[test]
fn plain_and_saturating_e5m2_decode_every_code_alike_so_one_accessor_reads_both() {
    use proxima_numeric::float_layout_codec::decode;

    let differing: Vec<u32> = (0u32..256)
        .filter(|&code| {
            decode(code, FloatLayout::E5M2).to_bits()
                != decode(code, FloatLayout::E5M2_SATURATING).to_bits()
        })
        .collect();
    assert_eq!(
        differing,
        Vec::<u32>::new(),
        "the layouts differ only in how overflow encodes"
    );

    let read_of = |codec: Codec| operand_read(&[Some(codec)], 0, "index", Some(codec));
    let plain = read_of(Codec::BFloat8);
    assert_eq!(plain, read_of(Codec::Bf8E5M2));
    assert!(plain.starts_with("packed_element_0(in0, "));
}

#[test]
fn brain_float_scalar_codecs_read_packed_bytes_directly() {
    let bf8 = Codec::Bf8E5M2;
    let bf8_read = operand_read(&[Some(bf8)], 0, "native_packed_index", Some(bf8));
    assert!(bf8_read.starts_with("packed_element_0(in0, "), "{bf8_read}");
    let mut bf8_preamble = String::new();
    signature_tokens_prelude::render_packed_accessors(&mut bf8_preamble, &[Some(bf8)]);
    assert!(bf8_preamble.contains("packed_element_0("), "{bf8_preamble}");
    let bf8_accessor =
        layout_render::layout_unpack_msl(FloatLayout::E5M2_SATURATING, "bf8_e5m2_element")
            .expect("an eight-bit layout has a flat accessor");
    assert!(bf8_accessor.contains("bf8_e5m2_element(device const uchar *payload, uint index)"));
    assert!(bf8_accessor.contains("payload[offset + 0u]"));

    let bf4 = Codec::Bf4E2M1;
    let bf4_read = operand_read(&[Some(bf4)], 0, "native_packed_index", Some(bf4));
    assert!(bf4_read.starts_with("packed_element_0(in0, "), "{bf4_read}");
    assert!(bf4_read.contains("native_packed_index"), "{bf4_read}");
    let bf4_accessor = layout_render::layout_unpack_msl(FloatLayout::E2M1, "bf4_e2m1_element")
        .expect("a four-bit layout has a flat accessor");
    assert!(bf4_accessor.contains("uint bit = index * 4u;"));
    assert!(bf4_accessor.contains("(bit % 8u)) & 0xfu"));
}

#[test]
fn elementwise_broadcast_decodes_omitted_axes_before_selected_axes() {
    let mut program = Vec::new();
    let matrix = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(7), Extent::Static(256)],
            name: None,
        },
    );
    let row = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(7)],
            name: None,
        },
    );
    let equal = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Equal,
            operands: vec![
                (matrix, IndexMap::Affine(map::projection(2, &[0, 1]))),
                (row, IndexMap::Affine(map::projection(2, &[0]))),
            ],
            name: None,
        },
    );
    let shapes = infer(&program, &[]).expect("broadcast elementwise infers");
    let bound = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("broadcast elementwise lowers")
    .into_iter()
    .find(|candidate| candidate.node == equal)
    .expect("broadcast elementwise bound op");
    let source = render_elementwise(
        &lowered(&bound, NumericPolicy::default(), &EmitKnobs::default()),
        "broadcast_test",
        &[None, None],
        &EmitKnobs::default(),
    )
    .expect("broadcast elementwise renders");
    let divide_axis_one = "remaining /= (uint)u.extents[1];";
    let assign_axis_zero = "coord[0] = remaining;";
    let divide_position = source
        .find(divide_axis_one)
        .expect("axis one is divided out before axis zero is read");
    let assign_position = source
        .find(assign_axis_zero)
        .expect("the outermost axis takes the quotient without a modulo");
    assert!(divide_position < assign_position);
    assert!(!source.contains("remaining % (uint)u.extents[0]"));
}

pub(super) fn broadcast_over_trailing_axes(leading_extent: u32) -> BoundOp {
    let mut program = Vec::new();
    let tensor = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![
                Extent::Static(leading_extent),
                Extent::Static(6),
                Extent::Static(256),
            ],
            name: None,
        },
    );
    let plane = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(6), Extent::Static(256)],
            name: None,
        },
    );
    let scaled = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (tensor, IndexMap::Affine(map::projection(3, &[0, 1, 2]))),
                (plane, IndexMap::Affine(map::projection(3, &[1, 2]))),
            ],
            name: None,
        },
    );
    let shapes = infer(&program, &[]).expect("plane scale infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("plane scale lowers")
    .into_iter()
    .find(|candidate| candidate.node == scaled)
    .expect("plane scale bound op")
}

#[test]
fn elementwise_outermost_modulo_elision_changes_the_kernel_cache_key() {
    let unit_leading = broadcast_over_trailing_axes(1);
    let wide_leading = broadcast_over_trailing_axes(2);

    let unit_source = emit(&unit_leading, NumericPolicy::default())
        .expect("unit-leading plane scale emits")
        .source;
    let wide_source = emit(&wide_leading, NumericPolicy::default())
        .expect("wide-leading plane scale emits")
        .source;

    assert_ne!(unit_source, wide_source);
    assert_ne!(
        kernel_cache_key(&unit_leading, NumericPolicy::default()).expect("cache key builds"),
        kernel_cache_key(&wide_leading, NumericPolicy::default()).expect("cache key builds"),
        "two sources that differ on whether axis 1 is reduced modulo its extent must not share a pipeline"
    );
}

#[test]
fn elementwise_unit_leading_axis_is_never_decoded() {
    let mut program = Vec::new();
    let row = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(1), Extent::Static(1536)],
            name: None,
        },
    );
    let gamma = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(1536)],
            name: None,
        },
    );
    let scaled = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (row, IndexMap::Affine(map::projection(2, &[0, 1]))),
                (gamma, IndexMap::Affine(map::projection(2, &[1]))),
            ],
            name: None,
        },
    );
    let shapes = infer(&program, &[]).expect("hidden-width scale infers");
    let bound = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("hidden-width scale lowers")
    .into_iter()
    .find(|candidate| candidate.node == scaled)
    .expect("hidden-width scale bound op");
    let source = render_elementwise(
        &lowered(&bound, NumericPolicy::default(), &EmitKnobs::default()),
        "unit_axis_test",
        &[None, None],
        &EmitKnobs::default(),
    )
    .expect("hidden-width scale renders");
    assert!(source.contains("coord[1] = remaining;"));
    assert!(!source.contains("u.extents[0]"));
    assert!(!source.contains("remaining /="));
}

#[test]
fn a_large_elementwise_grid_decodes_its_thread_index_without_an_integer_divide() {
    let prefill_wide = broadcast_over_trailing_axes(64);

    let source = render_elementwise(
        &lowered(
            &prefill_wide,
            NumericPolicy::default(),
            &EmitKnobs::default(),
        ),
        "wide_scale",
        &[None, None],
        &EmitKnobs::default(),
    )
    .expect("a 98,304-element plane scale renders");

    assert!(source.contains("inline uint divmod_reciprocal("));
    assert!(
        source.contains("remaining = divmod_reciprocal(remaining, (uint)u.extents[2], coord[2]);")
    );
    assert!(
        !source.contains("remaining %"),
        "no runtime modulo survives in the wide form"
    );
    assert!(
        !source.contains("remaining /="),
        "no runtime divide survives in the wide form"
    );
}

#[test]
fn a_small_elementwise_grid_keeps_the_integer_decode() {
    let small = broadcast_over_trailing_axes(2);

    let source = render_elementwise(
        &lowered(&small, NumericPolicy::default(), &EmitKnobs::default()),
        "small_scale",
        &[None, None],
        &EmitKnobs::default(),
    )
    .expect("a 3,072-element plane scale renders");

    assert!(!source.contains("divmod_reciprocal"));
    assert!(source.contains("remaining % (uint)u.extents[2]"));
}

#[test]
fn the_reciprocal_decode_is_part_of_the_pipeline_identity() {
    let small = broadcast_over_trailing_axes(2);
    let wide = broadcast_over_trailing_axes(64);

    let knobs = EmitKnobs::default();
    let policy = NumericPolicy::default();
    let small_token = elementwise_addressing_cache_token(&lowered(&small, policy, &knobs), &knobs)
        .expect("elementwise has a token");
    let wide_token = elementwise_addressing_cache_token(&lowered(&wide, policy, &knobs), &knobs)
        .expect("elementwise has a token");

    assert!(wide_token.starts_with("_ear"), "wide token {wide_token}");
    assert!(small_token.starts_with("_ea4"), "small token {small_token}");
    assert_ne!(
        kernel_cache_key(&small, NumericPolicy::default()).expect("cache key builds"),
        kernel_cache_key(&wide, NumericPolicy::default()).expect("cache key builds"),
        "two sources that decode differently must not share a pipeline"
    );
}

fn reciprocal_divmod(numerator: u32, divisor: u32) -> (u32, u32) {
    let reciprocal = 1.0_f32 / divisor as f32;
    let mut quotient = (numerator as f32 * reciprocal) as i32;
    let residue = numerator as i32 - quotient * divisor as i32;
    quotient += i32::from(residue >= divisor as i32) - i32::from(residue < 0);
    let remainder = numerator - quotient as u32 * divisor;
    (quotient as u32, remainder)
}

#[test]
fn the_reciprocal_decode_equals_integer_division_for_every_numerator_up_to_its_ceiling() {
    let divisors = [
        1_u32, 2, 3, 5, 6, 7, 16, 31, 32, 33, 64, 100, 127, 128, 1000, 1023, 4095,
    ];
    let ceiling = RECIPROCAL_DECOMPOSITION_MAX_ELEMENTS as u32;
    let mut checked = 0_u64;

    for divisor in divisors {
        for numerator in 0..=ceiling {
            assert_eq!(
                reciprocal_divmod(numerator, divisor),
                (numerator / divisor, numerator % divisor),
                "numerator {numerator} divisor {divisor}"
            );
            checked += 1;
        }
    }

    assert_eq!(checked, divisors.len() as u64 * (u64::from(ceiling) + 1));
}

pub(crate) fn elementwise_tanh_op(extent: u32) -> BoundOp {
    let mut program = Vec::new();
    let source = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(extent)],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Tanh,
            operands: vec![(source, IndexMap::Affine(map::projection(1, &[0])))],
            name: None,
        },
    );
    let shapes = infer(&program, &[]).expect("elementwise infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("elementwise lowers")
    .into_iter()
    .next()
    .expect("one bound emitted")
}

pub(super) use super::golden_support::matmul_op;

/// `[rows, k] x [tokens, k] -> [tokens, rows]`, reduced over `k`, with the
/// packed weight and the activation EACH storing `k` as their own innermost
/// (contiguous, stride-1) dim -- the shape
/// `packed_row_multi_row_unroll_ab.rs`'s own `matmul_program` builds.
/// Unlike [`matmul_op`] (a literal `[m,k] x [k,n] -> [m,n]` matrix multiply,
/// where the SECOND operand's own `k` dim is never contiguous), this is the
/// shape `push_packed_row_blocked_body`'s multi-row admission
/// (`split_token_feature_axes`, `classify_packed_row_block`'s own doc) needs
/// to actually classify a token axis: output axis 0 (`tokens`) depends only
/// on the activation, axis 1 (`rows`) only on the weight, so `token_axes =
/// [0]` and `feature_axes = [1]` — the `[token, feature]` output order
/// `split_token_feature_axes` requires for `reassembled == output_axes` to
/// hold.
pub(super) fn packed_row_multi_token_op(tokens: u32, k: u32, rows: u32) -> BoundOp {
    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(rows), Extent::Static(k)],
            name: None,
        },
    );
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(tokens), Extent::Static(k)],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (weight, IndexMap::Affine(map::projection(3, &[1, 2]))),
                (activation, IndexMap::Affine(map::projection(3, &[0, 2]))),
            ],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: Some("packed_row_multi_token_matmul".into()),
        }),
    );
    let shapes = infer(&program, &[]).expect("packed row multi-token op infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("packed row multi-token op lowers")
    .into_iter()
    .next()
    .expect("one fused bound emitted")
}

/// Whether the single-activation Q4_0 plain-product body is ggml's inline
/// nibble dot (`push_q4_0_native_body`). That body owns its whole `ib` loop and
/// has no `sgitg`/`split` stride.
fn q4_0_native_body_selected() -> bool {
    cfg!(feature = "metal-q4_0-native")
}

/// The cross-simdgroup tail of a single-activation row-blocked body: a single
/// simdgroup has no second simdgroup, so no partials, no `sgitg` and no
/// `split` in the kernel.
fn assert_split_k_combine_rendered(source: &str) {
    for fragment in ["partial_sums[", "sgitg", "split"] {
        assert!(
            !source.contains(fragment),
            "the single-simdgroup route must not render `{fragment}`:\n{source}"
        );
    }
}

fn render_split_combine(rows: usize, k_split: usize) -> String {
    let bound = matmul_op(4, 256, 3);
    let mut source = String::new();
    push_packed_row_combine_and_write(
        &mut source,
        bound.node,
        ScalarOp::Add,
        rows,
        k_split,
        2,
        &[0, 1],
        None,
        "float",
        &ComposedBody::leaf(ScalarOp::Identity),
        &[],
    )
    .expect("an Add reduce has a simd combine, so the packed row tail renders");
    source
}

#[proxima::test]
#[case::two_simdgroups(2)]
#[case::four_simdgroups(4)]
async fn split_combine_declares_partials_one_barrier_and_a_fixed_order_fold(
    #[case] k_split: usize,
) {
    let rows = 4;

    let source = render_split_combine(rows, k_split);

    let declaration = format!("threadgroup float partial_sums[{k_split}][{rows}];");
    assert!(source.contains(&declaration), "{source}");
    assert!(
        source.contains("if (lane == 0u) { partial_sums[sgitg][q] = reduced; }"),
        "{source}"
    );
    assert_eq!(
        source
            .matches("threadgroup_barrier(mem_flags::mem_threadgroup);")
            .count(),
        1,
        "{source}"
    );
    let barrier_at = source
        .find("threadgroup_barrier(")
        .expect("barrier is emitted");
    let writer_at = source
        .find("if (sgitg == 0u && lane == 0u) {")
        .expect("simdgroup 0 writes the output");
    assert!(
        barrier_at < writer_at,
        "every simdgroup must reach the barrier before simdgroup 0 folds:\n{source}"
    );
    assert!(
        source.contains("float total = partial_sums[0][q];"),
        "{source}"
    );
    assert!(
        source.contains(&format!("for (uint s = 1u; s < {k_split}u; ++s) {{")),
        "{source}"
    );
    assert!(
        source.contains("total = (total + partial_sums[s][q]);"),
        "{source}"
    );
    assert!(
        !source.contains("atomic"),
        "the fold is deterministic, never atomic:\n{source}"
    );
}

#[test]
fn split_combine_barrier_is_not_nested_inside_a_branch() {
    let source = render_split_combine(2, 2);

    let before_barrier = &source[..source
        .find("threadgroup_barrier(")
        .expect("barrier is emitted")];
    let opened = before_barrier.matches('{').count();
    let closed = before_barrier.matches('}').count();

    assert_eq!(
        opened, closed,
        "the barrier sits at kernel-body depth, outside every branch:\n{source}"
    );
}

#[test]
fn split_combine_at_one_simdgroup_is_the_single_simdgroup_tail() {
    let source = render_split_combine(2, 1);

    let expected = concat!(
        "    float reduced_row0 = simd_sum(sumf[0]);\n",
        "    float reduced_row1 = simd_sum(sumf[1]);\n",
        "    if (lane < 2u) {\n",
        "        float reduced = (lane == 0u ? reduced_row0 : reduced_row1);\n",
        "        long flat = group_first + (long)lane;\n",
        "        if (flat < u.output_total) {\n",
        "            long lane_coord[2];\n",
        "            lane_coord[0] = (lane == 0u ? coord_q_cache[0][0] : coord_q_cache[1][0]);\n",
        "            lane_coord[1] = (lane == 0u ? coord_q_cache[0][1] : coord_q_cache[1][1]);\n",
        "            long out_offset = u.out_base;\n",
        "            out_offset += lane_coord[0] * u.out_strides[0];\n",
        "            out_offset += lane_coord[1] * u.out_strides[1];\n",
        "            out[out_offset] = reduced;\n",
        "        }\n",
        "    }\n",
    );
    assert_eq!(source, expected);
}

#[proxima::test]
#[case::two_simdgroups(2, "(gid / 32u) % 2u", "(long)gid / 64")]
#[case::four_simdgroups(4, "(gid / 32u) % 4u", "(long)gid / 128")]
async fn split_combine_preamble_derives_the_simdgroup_from_the_thread_id(
    #[case] k_split: usize,
    #[case] sgitg_expr: &str,
    #[case] output_index_expr: &str,
) {
    let mut source = String::new();

    push_packed_row_split_preamble(&mut source, k_split);

    let expected = format!(
        "    long output_index = {output_index_expr};\n    uint sgitg = {sgitg_expr};\n    uint lane = gid % 32u;\n"
    );
    assert_eq!(source, expected);
}

/// Host model of the combine's arithmetic: each simdgroup's lanes sum to one
/// partial (`simd_sum`), lane 0 stores it at `partial_sums[sgitg]`, and
/// simdgroup 0 folds slots `0, 1, 2, ...` in order. The values are chosen so
/// float addition is not associative: the fixed order is observable.
#[test]
fn split_combine_fold_equals_the_sequential_sum_in_the_fixed_order() {
    let lane_partials: [[f32; 4]; 4] = [
        [1.0e8, 0.5, 0.25, 0.125],
        [-1.0e8, 1.0, 1.0, 1.0],
        [3.0, 4.0, 5.0, 6.0],
        [1.0e-3, 2.0e-3, 3.0e-3, 4.0e-3],
    ];
    let simdgroup_sums: Vec<f32> = lane_partials
        .iter()
        .map(|lanes| lanes.iter().sum::<f32>())
        .collect();

    let mut partial_sums = [0.0_f32; 4];
    for (sgitg, partial) in simdgroup_sums.iter().enumerate() {
        partial_sums[sgitg] = *partial;
    }
    let mut total = partial_sums[0];
    for partial in partial_sums.iter().skip(1) {
        total += partial;
    }

    let sequential =
        ((simdgroup_sums[0] + simdgroup_sums[1]) + simdgroup_sums[2]) + simdgroup_sums[3];
    let reversed =
        ((simdgroup_sums[3] + simdgroup_sums[2]) + simdgroup_sums[1]) + simdgroup_sums[0];
    assert_eq!(total.to_bits(), sequential.to_bits());
    assert_ne!(
        total.to_bits(),
        reversed.to_bits(),
        "the model values must make the fold order observable, otherwise this test proves nothing"
    );
}

/// The cache key, emitted source and dispatch shape of `bound` under explicit
/// `knobs`: the multi-row experiments are passed as [`EmitKnobs`] fields, so
/// two configurations coexist in one test thread without touching the process
/// environment.
#[cfg(feature = "metal-core")]
fn key_source_dispatch(
    bound: &BoundOp,
    knobs: &EmitKnobs,
) -> (String, String, (Vec<Binding>, GridSpec)) {
    let policy = NumericPolicy::default();
    let bound = &lowered(bound, policy, knobs);
    let key = kernel_cache_key_with_knobs(bound, policy, knobs).expect("cache key builds");
    let source = emit_with_knobs(bound, policy, knobs)
        .expect("kernel emits")
        .source;
    let dispatch = kernel_dispatch_shape(bound, policy, &EmitKnobs::default())
        .expect("dispatch shape resolves");
    (key, source, dispatch)
}

/// A gathered expert projection over every selected expert at once: output
/// `[sequence, selected, rows]`, reduced over `k`, the route a
/// `[sequence, selected]` tensor. `activation_per_selected` gives the
/// activation its own `[sequence, selected, k]` rows (a down projection)
/// instead of one `[sequence, k]` row shared by every selected expert (gate and up).
#[cfg(feature = "metal-grouped-gemm")]
pub(super) fn stacked_gathered_matmul_op(
    sequence: u32,
    selected: u32,
    experts: u32,
    rows: u32,
    k: u32,
    activation_per_selected: bool,
) -> BoundOp {
    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![
                Extent::Static(experts),
                Extent::Static(rows),
                Extent::Static(k),
            ],
            name: None,
        },
    );
    let route = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(sequence), Extent::Static(selected)],
            name: None,
        },
    );
    let activation_shape = if activation_per_selected {
        vec![
            Extent::Static(sequence),
            Extent::Static(selected),
            Extent::Static(k),
        ]
    } else {
        vec![Extent::Static(sequence), Extent::Static(k)]
    };
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: activation_shape,
            name: None,
        },
    );
    let activation_map = if activation_per_selected {
        map::projection(4, &[0, 1, 3])
    } else {
        map::projection(4, &[0, 3])
    };
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (
                    weight,
                    IndexMap::Computed {
                        indices: route,
                        index_map: map::projection(4, &[0, 1]),
                        base: map::IndexPattern {
                            iter_rank: 4,
                            axes: vec![
                                map::AxisIndex::default(),
                                map::AxisIndex {
                                    terms: core::iter::once(AxisTerm::projection(2)).collect(),
                                    offset: 0,
                                    len: None,
                                },
                                map::AxisIndex {
                                    terms: core::iter::once(AxisTerm::projection(3)).collect(),
                                    offset: 0,
                                    len: None,
                                },
                            ],
                        },
                        gathered_dim: 0,
                    },
                ),
                (activation, IndexMap::Affine(activation_map)),
            ],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(4, &[0, 1, 2, 3])),
            out_map: IndexMap::Affine(map::projection(4, &[0, 1, 2])),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    let shapes = infer(&program, &[]).expect("stacked gathered matmul infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("stacked gathered matmul lowers")
    .into_iter()
    .next()
    .expect("one fused bound emitted")
}

/// A stacked down projection folded over its selected axis in the same reduce:
/// iteration axes are `(sequence, selected, reduction, rows)`, the route moves
/// along `selected` (a reduced axis), the activation is one `[sequence,
/// selected, reduction]` row per selected expert, and the output is
/// `[sequence, rows]`.
pub(crate) fn selection_folded_matmul_op(
    sequence: u32,
    selected: u32,
    experts: u32,
    rows: u32,
    k: u32,
) -> BoundOp {
    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![
                Extent::Static(experts),
                Extent::Static(rows),
                Extent::Static(k),
            ],
            name: None,
        },
    );
    let route = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(sequence), Extent::Static(selected)],
            name: None,
        },
    );
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![
                Extent::Static(sequence),
                Extent::Static(selected),
                Extent::Static(k),
            ],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (
                    weight,
                    IndexMap::Computed {
                        indices: route,
                        index_map: map::projection(4, &[0, 1]),
                        base: map::IndexPattern {
                            iter_rank: 4,
                            axes: vec![
                                map::AxisIndex::default(),
                                map::AxisIndex {
                                    terms: core::iter::once(AxisTerm::projection(3)).collect(),
                                    offset: 0,
                                    len: None,
                                },
                                map::AxisIndex {
                                    terms: core::iter::once(AxisTerm::projection(2)).collect(),
                                    offset: 0,
                                    len: None,
                                },
                            ],
                        },
                        gathered_dim: 0,
                    },
                ),
                (activation, IndexMap::Affine(map::projection(4, &[0, 1, 2]))),
            ],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(4, &[0, 1, 2, 3])),
            out_map: IndexMap::Affine(map::projection(4, &[0, 3])),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    let shapes = infer(&program, &[]).expect("selection folded matmul infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("selection folded matmul lowers")
    .into_iter()
    .next()
    .expect("one fused bound emitted")
}

/// A route that moves along a reduced axis cannot share one fetched expert
/// across a simdgroup, so the fold must take the body that fetches the route
/// per reduction step. At the largest shape the combine fuses (a prefill chunk)
/// and at a decode step alike, the route-varying reduce is neither cooperative
/// nor a tiled/packed-row candidate, and the emitted kernel reads its route
/// inside the reduction loop, once per `(selected, reduction)` coordinate.
#[proxima::test]
#[case::prefill_chunk(512)]
#[case::decode_step(1)]
async fn a_route_that_moves_along_a_reduced_axis_renders_the_serial_body_fetching_per_step(
    #[case] sequence: u32,
) {
    let bound = selection_folded_matmul_op(sequence, 8, 32, 128, 256);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q8_0);

    assert!(!bound.reduce_admits_tree, "{sequence} tokens");

    let kernel = emit(&bound, NumericPolicy::default()).expect("selection fold emits");
    let loop_start = kernel
        .source
        .find("for (long r = 0; r < u.reduction_total; r++)")
        .expect("the serial body loops over the flattened reduction");
    let fetch = kernel
        .source
        .find("gather_idx0[gather_off0]")
        .expect("the route is read");
    assert!(
        fetch > loop_start,
        "the route read must sit inside the reduction loop: {}",
        kernel.source
    );
    assert!(!kernel.source.contains("simd_sum"), "{}", kernel.source);
}

pub(crate) fn gathered_matmul_op(tokens: u32, experts: u32, rows: u32, k: u32) -> BoundOp {
    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![
                Extent::Static(experts),
                Extent::Static(rows),
                Extent::Static(k),
            ],
            name: None,
        },
    );
    let route = append(
        &mut program,
        Op::Input {
            dtype: DType::INT32,
            shape: vec![Extent::Static(tokens)],
            name: None,
        },
    );
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(tokens), Extent::Static(k)],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (
                    weight,
                    IndexMap::Computed {
                        indices: route,
                        index_map: map::projection(3, &[0]),
                        base: map::IndexPattern {
                            iter_rank: 3,
                            axes: vec![
                                map::AxisIndex::default(),
                                map::AxisIndex {
                                    terms: core::iter::once(AxisTerm::projection(1)).collect(),
                                    offset: 0,
                                    len: None,
                                },
                                map::AxisIndex {
                                    terms: core::iter::once(AxisTerm::projection(2)).collect(),
                                    offset: 0,
                                    len: None,
                                },
                            ],
                        },
                        gathered_dim: 0,
                    },
                ),
                (activation, IndexMap::Affine(map::projection(3, &[0, 2]))),
            ],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    let shapes = infer(&program, &[]).expect("gathered matmul infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("gathered matmul lowers")
    .into_iter()
    .next()
    .expect("one fused bound emitted")
}

#[cfg(feature = "metal-grouped-gemm")]
pub(crate) fn stacked_moe_layers(
    layers: u32,
    sequence: u32,
    experts: u32,
    selected: u32,
    embedding: u32,
    hidden: u32,
) -> Vec<BoundOp> {
    let mut program = Vec::new();
    let mut leaf = |shape: Vec<u32>, name: &str| {
        input_leaf(
            &mut program,
            DType::FLOAT32,
            shape.into_iter().map(Extent::Static).collect(),
            name,
        )
    };
    let mut hidden_states = leaf(vec![sequence, embedding], "x");
    let mut weights = Vec::new();
    let mut layer_inputs = Vec::new();
    for layer in 0..layers {
        let logits = leaf(vec![sequence, experts], &format!("logits_{layer}"));
        let expert_w_gate = leaf(
            vec![experts, embedding, hidden],
            &format!("expert_w_gate_{layer}"),
        );
        let expert_w_up = leaf(
            vec![experts, embedding, hidden],
            &format!("expert_w_up_{layer}"),
        );
        let expert_w_down = leaf(
            vec![experts, hidden, embedding],
            &format!("expert_w_down_{layer}"),
        );
        weights.extend([expert_w_gate, expert_w_up, expert_w_down]);
        layer_inputs.push((logits, expert_w_gate, expert_w_up, expert_w_down));
    }
    let ones = scalar_constant(&mut program, 1.0);
    for (layer, (logits, expert_w_gate, expert_w_up, expert_w_down)) in
        layer_inputs.into_iter().enumerate()
    {
        let moe_spec = MoeFfnSpec {
            router: MoeRouter::Logits(logits),
            expert_w_gate,
            expert_w_up,
            expert_w_down,
            expert_count: experts,
            expert_used_count: selected,
            ones,
            gating: ExpertGatingFunc::Softmax,
            expert_bias: None,
            expert_scale: None,
            activation: Activation::Silu,
            strategy: MoeProjectionStrategy::Stacked,
        };
        let (output, _site) = append_moe_ffn(&mut program, layer as u32, hidden_states, &moe_spec)
            .expect("stacked routed ffn lowers");
        hidden_states = output;
    }
    let shapes = infer(&program, &[]).expect("stacked routed ffn infers");
    let dense = Vec::new();
    let blocks: Vec<proxima_tensor::QuantizedBlock> = proxima_tensor::block_node_ids(&program)
        .iter()
        .map(|node| {
            if weights.contains(node) {
                proxima_tensor::QuantizedBlock::Packed {
                    codec: Codec::Q8_0,
                    bytes: &[],
                }
            } else {
                proxima_tensor::QuantizedBlock::from(dense.as_slice())
            }
        })
        .collect();
    let mut bound = proxima_tensor::bind::bind_with_leaf_formats(
        &program,
        &shapes,
        &[hidden_states],
        &proxima_tensor::bind::LeafFormats::from_blocks(&program, &blocks),
        NumericPolicy::default(),
    )
    .expect("stacked routed ffn binds");
    correct_packed_matmul_layouts(&mut bound)
        .expect("packed operands address at their native layout");
    lower(&mut bound, NumericPolicy::default(), &executes());
    bound
}

#[expect(
    dead_code,
    reason = "fixture retained for the rejected physical-axis permutation case"
)]
fn permuted_reduction_matmul_op(weight_format: Codec) -> BoundOp {
    let mut program = Vec::new();
    let gated = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(64), Extent::Static(2), Extent::Static(2)],
            name: None,
        },
    );
    let weight = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(3), Extent::Static(256)],
            name: None,
        },
    );
    let product = proxima_tensor::spec::elementwise(
        &mut program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(gated, "jug->jugd"), (weight, "d,4*j+2*u+g->jugd")],
    )
    .expect("permuted product builds");
    proxima_tensor::spec::reduce(
        &mut program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        "jugd->jugd",
        "d->jugd",
    )
    .expect("permuted reduce builds");
    let shapes = infer(&program, &[]).expect("permuted reduction matmul infers");
    let dense = Vec::new();
    let blocks: Vec<proxima_tensor::QuantizedBlock> = proxima_tensor::block_node_ids(&program)
        .iter()
        .map(|node| {
            if *node == weight {
                proxima_tensor::QuantizedBlock::Packed {
                    codec: weight_format,
                    bytes: &[],
                }
            } else {
                proxima_tensor::QuantizedBlock::from(dense.as_slice())
            }
        })
        .collect();
    let mut resolved = proxima_tensor::bind::bind_with_leaf_formats(
        &program,
        &shapes,
        &[terminal(&program)],
        &proxima_tensor::bind::LeafFormats::from_blocks(&program, &blocks),
        NumericPolicy::default(),
    )
    .expect("permuted reduction matmul lowers");
    proxima_tensor::correct_packed_matmul_layouts(&mut resolved)
        .expect("packed operands address at their native layout");
    lower(&mut resolved, NumericPolicy::default(), &executes());
    resolved
        .into_iter()
        .next()
        .expect("one fused bound emitted")
}

fn cached_attention_op() -> BoundOp {
    let operands = (0..8)
        .map(|index| {
            (
                NodeId(index),
                Layout {
                    base: 0,
                    strides: vec![1].into(),
                },
                None,
                None,
            )
        })
        .collect();
    BoundOp::new(
        NodeId(8),
        DType::FLOAT32,
        vec![1, 1, 1, 4],
        BoundOpKind::CachedAttention {
            operands,
            query_rows: 1,
            cached_key_rows: 1,
            new_key_rows: 1,
            kv_heads: 1,
            query_groups: 1,
            head_dim: 4,
            rotary_dim: 4,
            scale: 0.5,
            cached_lower_inclusive: i64::MIN,
            new_upper_inclusive: 0,
            arithmetic: proxima_tensor::CachedAttentionArithmetic::OnlineF32,
            attention_sink: false,
            planes: proxima_tensor::bind::ScorePlanes::Paired,
        },
    )
}

/// The single-range fused (nine-operand, `single_range_dynamic`) sibling
/// of [`cached_attention_op`] -- the ninth operand carries the live
/// `cached_len` at run time (`BoundOpKind::CachedAttention`'s own doc),
/// and that shape is real, structural `cached_key_rows == 0`
/// (`cached_attention_single_range_candidates`'s own bind-time
/// construction folds the WHOLE context into the "new" slot). The two
/// `u64` parameters here are kept as the COMPILED `kv-capacity-bucket`
/// extent's two halves for every existing call site's own doc/comments
/// ("capacity N") to stay accurate, but both fold into `new_key_rows`
/// alone so the constructed op matches the real single-range invariant
/// -- a test can still vary their SUM freely to prove `entry_name`/the
/// rendered body do not key on it (redesign §5 option 2), since neither
/// field is ever baked as a literal on this path (`row_count_decl`'s own
/// `single_range_dynamic` arm reads both off `u.cached_key_rows`/
/// `u.new_key_rows` at run time instead).
fn cached_attention_op_dynamic(cached_key_rows: u64, new_key_rows: u64) -> BoundOp {
    let operands = (0..9)
        .map(|index| {
            (
                NodeId(index),
                Layout {
                    base: 0,
                    strides: vec![1].into(),
                },
                None,
                None,
            )
        })
        .collect();
    BoundOp::new(
        NodeId(9),
        DType::FLOAT32,
        vec![1, 1, 1, 4],
        BoundOpKind::CachedAttention {
            operands,
            query_rows: 1,
            cached_key_rows: 0,
            new_key_rows: cached_key_rows + new_key_rows,
            kv_heads: 1,
            query_groups: 1,
            head_dim: 4,
            rotary_dim: 4,
            scale: 0.5,
            cached_lower_inclusive: i64::MIN,
            new_upper_inclusive: 0,
            arithmetic: proxima_tensor::CachedAttentionArithmetic::OnlineF32,
            attention_sink: false,
            planes: proxima_tensor::bind::ScorePlanes::Paired,
        },
    )
}

/// Same shape as [`matmul_op`] but with a caller-chosen reduce op, so a
/// test can hold the fused `weight * activation` body fixed and vary only
/// `reduce_op` — the one axis [`is_plain_product_reduce`] gates on beyond
/// the body shape itself.
pub(crate) fn matmul_op_with_reduce(m: u32, k: u32, n: u32, reduce_op: ScalarOp) -> BoundOp {
    let mut program = Vec::new();
    let lhs = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(m), Extent::Static(k)],
            name: None,
        },
    );
    let rhs = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(k), Extent::Static(n)],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (lhs, IndexMap::Affine(map::projection(3, &[0, 2]))),
                (rhs, IndexMap::Affine(map::projection(3, &[2, 1]))),
            ],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: reduce_op,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: Some("matmul_reduce".into()),
        }),
    );
    let shapes = infer(&program, &[]).expect("matmul infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("matmul lowers")
    .into_iter()
    .next()
    .expect("one fused bound emitted")
}

/// `op` with its first operand reading a Q4_K-packed leaf: the K-quant shape the row-blocked
/// fixtures describe.
fn q4k_row(op: BoundOp) -> BoundOp {
    let weight_node = op.operands()[0].0;
    reading_packed(op, weight_node, Codec::Q4K)
}

#[test]
fn q4k_row_blocked_matmul_uses_paired_nibble_decode() {
    // 256 == Q4K_BLOCK_ELEMENTS exactly: one super-block, so
    // packed_row_block matches and this is the real matmul shape the
    // the paired decode path exists for (`docs/discipline.md` ROW 257).
    let bound = matmul_op(4, 256, 5);
    let bound = q4k_row(bound);

    assert!(
        packed_row_block_lowered(&bound, &EmitKnobs::default())
        .is_some(),
        "test fixture must actually take the row-blocked path for this assertion to mean anything"
    );

    let source = emit(&bound, NumericPolicy::default())
        .expect("emits")
        .source;
    assert!(
        source.contains("blk_ptr[q] = in0 + "),
        "Add-reduce over a plain weight*activation body must take the paired decode path:\n{source}"
    );
    assert!(
        !source.contains("hdr.scale * levels[j] - hdr.minimum"),
        "the per-element dequant expression must not remain once the scale-deferred path is taken:\n{source}"
    );
}

/// Gate (1) of `docs/discipline.md`'s horizontal-packed-merge design
/// note: the merged `mv_row_blocked_z` kernel's text must differ from the
/// unmerged kernel's ONLY by the base-table preamble
/// ([`splice_horizontal_merge_base_table`]'s own doc), and its
/// `kernel_identity` must carry `_z8` so it can never share a
/// `PIPELINE_CACHE` entry with the unmerged N=1 kernel.
#[cfg(feature = "metal-horizontal-merge")]
mod horizontal_merge_base_table_splice_tests {

    use proxima_numeric::NumericPolicy;

    use super::super::{Codec, EmitError, emit, splice_horizontal_merge_base_table};
    use super::matmul_op;
    use crate::fixture_format::reading_packed;
    use crate::identity::{KernelLanguage, MetalOnlyExtras, kernel_identity};

    /// The exact literal `splice_horizontal_merge_base_table` inserts --
    /// kept here, spelled out, rather than re-deriving it by calling the
    /// function again, so the assertion below is a genuine round-trip
    /// proof and not a tautology.
    const STRUCT_DECL: &str =
        "struct SliceBase { ulong weight_base; ulong activation_base; ulong output_base; };\n";

    /// A staged IQ3_S matvec declares scalar stage attributes; the merge widens `gid` to `uint3`,
    /// and Metal accepts only one vector width, so the stage attributes widen with it and the
    /// copy still reads the flattened scalars.
    #[test]
    fn a_merged_staged_level_kernel_widens_its_stage_attributes_with_the_grid_id()
    -> Result<(), EmitError> {
        let bound = super::matmul_op_with_reduce(4, 2048, 1, proxima_tensor::ScalarOp::Add);
        let bound = reading_packed(bound.clone(), bound.operands()[0].0, Codec::Iq3S);
        let mut merged = emit(&bound, NumericPolicy::default()).expect("staged level kernel emits");
        assert!(
            merged
                .source
                .contains("uint stage_tid [[thread_position_in_threadgroup]]"),
            "{}",
            merged.source
        );

        splice_horizontal_merge_base_table(
            &mut merged,
            bound.node,
            0,
            "uchar",
            1,
            "float",
            "float",
        )?;

        let source = &merged.source;
        assert!(
            source.contains("uint3 merge_gid [[thread_position_in_grid]]"),
            "{source}"
        );
        assert!(
            source.contains("uint3 stage_tid3 [[thread_position_in_threadgroup]]"),
            "{source}"
        );
        assert!(
            source.contains("uint3 stage_threads3 [[threads_per_threadgroup]]"),
            "{source}"
        );
        assert!(!source.contains("uint stage_tid [["), "{source}");
        assert!(source.contains("    uint stage_tid = stage_tid3.x + stage_threads3.x * (stage_tid3.y + stage_threads3.y * stage_tid3.z);\n"), "{source}");
        Ok(())
    }

    /// The text assertions above do not prove Metal accepts the merged signature (the clash this
    /// widening exists for is a compiler error), so the merged staged kernels are also compiled.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_merged_staged_level_kernel_compiles_with_the_metal_toolchain() -> Result<(), EmitError> {
        let cases = [
            (Codec::Iq3S, "iq3_s_element_stage"),
            (Codec::Iq4Xs, "iq4_xs_element_stage"),
        ];
        let mut compiled = 0usize;
        for (codec, stage) in cases {
            let bound = super::matmul_op_with_reduce(4, 2048, 1, proxima_tensor::ScalarOp::Add);
            let bound = reading_packed(bound.clone(), bound.operands()[0].0, codec);
            let mut merged =
                emit(&bound, NumericPolicy::default()).expect("staged level kernel emits");
            splice_horizontal_merge_base_table(
                &mut merged,
                bound.node,
                0,
                "uchar",
                1,
                "float",
                "float",
            )?;
            assert!(
                merged.source.contains(stage),
                "{codec:?}: {}",
                merged.source
            );

            let directory = tempfile::tempdir().expect("tempdir");
            let metal_path = directory.path().join("kernel.metal");
            std::fs::write(&metal_path, &merged.source).expect("write metal source");
            let output = std::process::Command::new("xcrun")
                .args(["-sdk", "macosx", "metal", "-c"])
                .arg(&metal_path)
                .arg("-o")
                .arg(directory.path().join("kernel.air"))
                .output()
                .expect("metal toolchain is a red gate, not a skip");

            assert!(
                output.status.success(),
                "{codec:?}: merged kernel failed to compile:\n{}\n{}",
                merged.source,
                String::from_utf8_lossy(&output.stderr)
            );
            compiled += 1;
        }
        assert_eq!(
            compiled, 2,
            "compiled {compiled} merged staged kernels, expected 2"
        );
        Ok(())
    }

    #[test]
    fn merged_kernel_text_differs_from_unmerged_only_by_the_base_table_preamble()
    -> Result<(), EmitError> {
        let bound = matmul_op(4, 256, 5);
        let weight_node = bound.operands()[0].0;
        let bound = reading_packed(bound, weight_node, Codec::Q4K);

        let unmerged = emit(&bound, NumericPolicy::default()).expect("unmerged emits");
        let mut merged = unmerged.clone();
        splice_horizontal_merge_base_table(
            &mut merged,
            bound.node,
            0,
            "uchar",
            1,
            "float",
            "float",
        )?;

        assert!(
            merged.source.contains(STRUCT_DECL),
            "merged kernel must declare SliceBase:\n{}",
            merged.source
        );
        assert!(
            merged.source.contains("base_table[merge_gid.z]"),
            "merged kernel must index the base table by the z grid coordinate:\n{}",
            merged.source
        );
        // Metal rejects a signature mixing a scalar and a vector
        // thread-position attribute, so the splice widens the existing
        // `gid` parameter to `uint3 merge_gid` instead of adding a
        // second, separately-attributed parameter.
        assert!(
            !merged
                .source
                .contains("uint gid [[thread_position_in_grid]]"),
            "the merged kernel must not keep the scalar gid parameter:\n{}",
            merged.source
        );
        assert!(
            merged
                .source
                .contains("uint3 merge_gid [[thread_position_in_grid]]"),
            "the merged kernel must declare the widened vector gid parameter:\n{}",
            merged.source
        );

        let vector_gid = "uint3 merge_gid [[thread_position_in_grid]]";
        let scalar_gid = "uint gid [[thread_position_in_grid]]";
        let extra_params = ",\n    device const SliceBase* base_table [[buffer(4)]]";
        let preamble = "    uint gid = merge_gid.x;\n    SliceBase merge_base = base_table[merge_gid.z];\n    device const uchar* sliced_weight = (device const uchar*)((device const uchar*)in0 + merge_base.weight_base);\n    device const float* sliced_other = (device const float*)((device const uchar*)in1 + merge_base.activation_base);\n    device float* sliced_out = (device float*)((device uchar*)out + merge_base.output_base);\n";

        let mut restored = merged.source.replacen(STRUCT_DECL, "", 1);
        restored = restored.replacen(extra_params, "", 1);
        restored = restored.replacen(preamble, "", 1);
        restored = restored.replacen(vector_gid, scalar_gid, 1);
        restored = restored.replace("sliced_weight", "in0");
        restored = restored.replace("sliced_other", "in1");
        restored = restored.replace("sliced_out", "out");

        assert_eq!(
            restored, unmerged.source,
            "reversing the splice's known insertions and renames must exactly recover the \
             unmerged kernel text -- any other diff is an UNDOCUMENTED change to the body"
        );
        Ok(())
    }

    #[test]
    fn merged_identity_carries_a_z8_suffix_the_unmerged_identity_never_carries() {
        let bound = matmul_op(4, 256, 5);
        let weight_node = bound.operands()[0].0;
        let bound = reading_packed(bound, weight_node, Codec::Q4K);
        let policy = NumericPolicy::default();

        let unmerged_extras = MetalOnlyExtras::default();
        let merged_extras = MetalOnlyExtras {
            dense_mma_input_layout: None,
            merged_z: Some(8),
            ..MetalOnlyExtras::default()
        };

        let unmerged_identity =
            kernel_identity(KernelLanguage::Metal, &bound, unmerged_extras, policy);
        let merged_identity = kernel_identity(KernelLanguage::Metal, &bound, merged_extras, policy);

        assert!(
            merged_identity.contains("_z8"),
            "a size-8 merge group must carry _z8 in its identity: {merged_identity}"
        );
        assert_eq!(
            merged_identity,
            format!("{unmerged_identity}_z8"),
            "the merged identity must be the unmerged identity plus exactly the _z8 suffix, \
             so a size-8 merge never collides with the unmerged N=1 kernel's cache entry"
        );
    }
}

/// A `RoundBatchedReduce` fixture: `gathered_matmul_op`'s own gathered
/// reduce, hand-wrapped into a `round_count`-round fold the way
/// `bind::apply_moe_round_group_fusion` would have collapsed it. A real
/// round-batched fold names `round_count` DISTINCT sibling route nodes in
/// `round_routes` -- this fixture reuses one `NodeId` for every round
/// since [`splice_round_batched_reduce_base_table`] only renders TEXT from
/// the gather SLOT number, never from which concrete `NodeId` each round
/// names.
#[cfg(feature = "metal-moe-mul-mat-id")]
pub(super) fn round_batched_matmul_op(round_count: u32) -> BoundOp {
    let BoundOp {
        node,
        dtype,
        extents,
        reduce_admits_tree,
        reduce_folds_as_tree,
        kind,
        ..
    } = gathered_matmul_op(4, 8, 16, 256);
    let BoundOpKind::Reduce {
        element_body,
        reduce_op,
        init,
        keep,
        operands,
        output_axes,
        out_layout,
        out_scatter,
        epilogue_body,
        epilogue_operands,
        epilogue_broadcast_axes,
        accumulator: _,
    } = kind
    else {
        unreachable!("gathered_matmul_op always binds to a Keep::Reduce fold")
    };
    let route_node = operands
        .iter()
        .find_map(|(_, _, lookup, _)| lookup.as_ref().map(|lookup| lookup.indices))
        .expect("gathered_matmul_op's own product operand gathers a route");
    BoundOp {
        reduce_admits_tree,
        reduce_folds_as_tree,
        ..BoundOp::new(
            node,
            dtype,
            extents,
            BoundOpKind::RoundBatchedReduce {
                element_body,
                reduce_op,
                init,
                keep,
                operands,
                output_axes,
                out_layout,
                out_scatter,
                epilogue_body,
                epilogue_operands,
                epilogue_broadcast_axes,
                round_count,
                round_routes: vec![route_node; round_count as usize],
                round_outputs: vec![node; round_count as usize],
            },
        )
    }
}

/// Mirrors `horizontal_merge_base_table_splice_tests` (gate (1) of its own
/// doc): the round-batched kernel's text must differ from round 0's own
/// unspliced kernel ONLY by the `RoundBase` preamble and the k-1 bound
/// `route_buf_{z}` parameters
/// ([`splice_round_batched_reduce_base_table`]'s own doc) -- the route side
/// is a `round_gid.z`-switched buffer SELECTION now, never a CPU-copied
/// offset into one shared buffer -- and it must slice ONLY the gathered
/// route and the output -- the shared weight/activation operands must
/// remain untouched, never renamed.
#[cfg(feature = "metal-moe-mul-mat-id")]
mod round_batched_reduce_base_table_splice_tests {

    use proxima_numeric::NumericPolicy;

    use super::super::{
        Binding, Codec, EmitError, emit, round_zero_reduce_bound,
        splice_round_batched_reduce_base_table,
    };
    use super::round_batched_matmul_op;
    use crate::fixture_format::reading_packed;
    use proxima_tensor::{BoundOpKind, NodeId};

    const STRUCT_DECL: &str = "struct RoundBase { ulong output_base; };\n";

    #[test]
    fn round_batched_kernel_text_differs_from_round_zero_only_by_the_round_base_preamble()
    -> Result<(), EmitError> {
        let round_batched = round_batched_matmul_op(4);
        let weight_node = round_batched.operands()[0].0;
        let round_batched = reading_packed(round_batched, weight_node, Codec::Q4K);
        let round_zero = round_zero_reduce_bound(&round_batched);

        let unspliced = emit(&round_zero, NumericPolicy::default()).expect("round 0 emits");
        let mut spliced = unspliced.clone();
        splice_round_batched_reduce_base_table(&mut spliced, &round_batched)?;

        assert!(
            spliced.source.contains(STRUCT_DECL),
            "spliced kernel must declare a single-field, output-only RoundBase:\n{}",
            spliced.source
        );
        assert!(
            spliced.source.contains("round_table[round_gid.z]"),
            "spliced kernel must index the round table by the z grid coordinate:\n{}",
            spliced.source
        );
        assert!(
            spliced.source.contains("switch (round_gid.z)"),
            "spliced kernel must switch on the z grid coordinate to pick this round's own \
             bound route buffer, never CPU-copy route contents:\n{}",
            spliced.source
        );
        assert!(
            !spliced
                .source
                .contains("uint gid [[thread_position_in_grid]]"),
            "the spliced kernel must not keep the scalar gid parameter:\n{}",
            spliced.source
        );
        assert!(
            spliced
                .source
                .contains("uint3 round_gid [[thread_position_in_grid]]"),
            "the spliced kernel must declare the widened vector gid parameter:\n{}",
            spliced.source
        );
        // round 0 selects its own gathered index buffer; every later round's
        // route is a separately bound parameter -- 4 rounds means
        // route_buf_1..route_buf_3, each selected only by the switch above.
        assert!(
            spliced
                .source
                .contains("case 0: sliced_route = gather_idx0; break;"),
            "round 0 must read its own gather_idx binding:\n{}",
            spliced.source
        );
        for round in 1..4 {
            assert!(
                spliced.source.contains(&format!("route_buf_{round}")),
                "spliced kernel must bind round {round}'s own route buffer:\n{}",
                spliced.source
            );
        }
        // the shared weight/activation operands are gathered's OWN `in0`
        // (packed Q4K weight) and the plain `in1` activation -- neither may
        // be renamed: only the gathered route (`gather_idx0`) and `out`
        // move per round.
        assert!(
            spliced.source.contains("in0"),
            "the shared packed weight operand must remain untouched:\n{}",
            spliced.source
        );
        assert!(
            spliced.source.contains("in1"),
            "the shared activation operand must remain untouched:\n{}",
            spliced.source
        );
        Ok(())
    }

    #[test]
    fn each_round_reads_the_route_buffer_bound_at_its_own_slot() -> Result<(), EmitError> {
        let mut round_batched = round_batched_matmul_op(4);
        let BoundOpKind::RoundBatchedReduce { round_routes, .. } = &mut round_batched.kind else {
            unreachable!("round_batched_matmul_op builds a RoundBatchedReduce")
        };
        let leader_route = round_routes[0];
        let later_routes: Vec<NodeId> = (1..4).map(|round| NodeId(900 + round)).collect();
        round_routes.truncate(1);
        round_routes.extend(later_routes.iter().copied());
        let weight_node = round_zero_reduce_bound(&round_batched).operands()[0].0;
        let round_batched = reading_packed(round_batched, weight_node, Codec::Q4K);

        let kernel = emit(&round_batched, NumericPolicy::default())?;

        let route_slots_start = kernel.bindings.len() - later_routes.len();
        let expected_tail: Vec<Binding> = later_routes
            .iter()
            .map(|route| Binding::Indices(*route))
            .collect();
        assert_eq!(
            kernel.bindings[route_slots_start..],
            expected_tail,
            "the last k-1 bindings must be rounds 1.. own routes, in round order, so the hazard \
             walk sees each MoeTopK write as a read of this dispatch"
        );
        let leader_bindings = kernel
            .bindings
            .iter()
            .filter(|binding| **binding == Binding::Indices(leader_route))
            .count();
        assert_eq!(
            leader_bindings, 1,
            "round 0's route is its gathered operand's index buffer and must be bound exactly once"
        );
        for round in 1..=later_routes.len() {
            let declaration = format!(
                "route_buf_{round} [[buffer({})]]",
                route_slots_start + round - 1
            );
            assert!(
                kernel.source.contains(&declaration),
                "round {round}'s route_buf must sit at the slot its binding occupies \
                 ({declaration}):\n{}",
                kernel.source
            );
        }
        assert!(
            !kernel.source.contains("route_buf_0"),
            "round 0 reads its own gather_idx binding, never a second buffer:\n{}",
            kernel.source
        );
        let table_declaration = format!("round_table [[buffer({})]]", kernel.bindings.len());
        assert!(
            kernel.source.contains(&table_declaration),
            "the round table binds right after every kernel binding ({table_declaration}):\n{}",
            kernel.source
        );
        Ok(())
    }
}

/// `Q5_K` sibling of the test above: the same Add-reduce-over-plain-
/// product shape must select `q5k_pair_dot` (`Codec::supports_pair_dot`,
/// a structural fact of `Q5_K`'s block layout, not a cargo feature)
/// rather than the scalar per-element `q5k_value` loop
/// `push_packed_row_blocked_body`'s `Codec::Q5K` arm falls back to
/// when the reduce is not a plain product.
#[test]
fn q5k_row_blocked_matmul_uses_paired_nibble_decode() {
    let bound = matmul_op(4, 256, 5);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q5K);

    assert!(
        packed_row_block_lowered(&bound, &EmitKnobs::default())
        .is_some(),
        "test fixture must actually take the row-blocked path for this assertion to mean anything"
    );

    let source = emit(&bound, NumericPolicy::default())
        .expect("emits")
        .source;
    assert!(
        source.contains("blk_ptr[q] = in0 + "),
        "Add-reduce over a plain weight*activation body must take the paired decode path by default:\n{source}"
    );
    assert!(
        !source.contains("q5k_value(blk"),
        "the scalar per-element q5k_value dequant expression must not remain once the paired path is taken:\n{source}"
    );
}

/// `Q6_K` sibling of `q5k_row_blocked_matmul_uses_paired_nibble_decode`:
/// the same Add-reduce-over-plain-product shape must select
/// `q6k_pair_dot` (`Codec::supports_pair_dot`, a structural fact
/// of `Q6_K`'s block layout, not a cargo feature) rather than the
/// scalar per-element `q6k_value` loop `push_packed_row_blocked_body`'s
/// `Codec::Q6K` arm falls back to when the reduce is not a plain
/// product. This subsumes the pair of feature-gated marker tests this
/// landing replaced (`q6k_row_blocked_matmul_uses_paired_nibble_decode`/
/// `_uses_scalar_decode_by_default`) -- there is now exactly one
/// selection to assert, not a feature-on/feature-off pair.
#[test]
fn q6k_row_blocked_matmul_uses_paired_nibble_decode() {
    let bound = matmul_op(4, 256, 5);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q6K);

    assert!(
        packed_row_block_lowered(&bound, &EmitKnobs::default())
        .is_some(),
        "test fixture must actually take the row-blocked path for this assertion to mean anything"
    );

    let source = emit(&bound, NumericPolicy::default())
        .expect("emits")
        .source;
    assert!(
        source.contains("blk_ptr[q] = in0 + "),
        "Add-reduce over a plain weight*activation body must take the paired decode path by default:\n{source}"
    );
    assert!(
        !source.contains("q6k_value(blk"),
        "the scalar per-element q6k_value dequant expression must not remain once the paired path is taken:\n{source}"
    );
}

#[test]
fn one_token_gathered_q4k_matmul_uses_row_blocked_gather_body() {
    let bound = gathered_matmul_op(1, 3, 4, 256);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4K);
    let codecs = bound.operand_formats().collect::<Vec<_>>();

    assert!(
        classify_packed_row_block(&bound, &codecs, &EmitKnobs::default()).is_ok(),
        "one routed activation row selects one expert before the row-blocked reduction"
    );

    let source = emit(&bound, NumericPolicy::default())
        .expect("gathered q4k matmul emits")
        .source;
    assert!(
        source.contains("gather_idx0")
            && source.contains("weight_base[q] += fetched0 * u.gather_element_stride[0]")
            && source.contains("blk_ptr[q] = in0 + "),
        "the row-blocked body must select the routed expert slab before its block decode:\n{source}"
    );
}

#[test]
fn expert_source_uses_descriptor_codec_instead_of_checkpoint_codec() {
    let bound = gathered_matmul_op(1, 3, 4, 256);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4K);
    let kernel = emit_with_expert_sources(
        &bound,
        NumericPolicy::default(),
        &EmitKnobs::default(),
        weight_node,
    )
    .expect("emits expert source kernel");
    assert!(kernel.source.contains("mixed_expert_element_from_offset"));
    assert!(
        kernel
            .source
            .contains("mixed_expert_element_from_local(expert_base0, expert_codec0, walk0)"),
        "the selected descriptor must be hoisted into the hot loop:\n{}",
        kernel.source
    );
    assert!(
        kernel.source.matches("q4k_pair_dot(").count() == 1,
        "a mixed source must not retain the checkpoint's fixed Q4_K decoder:\n{}",
        kernel.source
    );
    assert!(!kernel.source.contains("q4k_element(in0"));
    assert!(!kernel.source.contains("q6k_element(in0"));
    if std::env::var_os("PROXIMA_DUMP_EXPERT_TEST_SOURCE").is_some() {
        eprintln!("{}", kernel.source);
    }
}

#[test]
fn uniform_expert_source_retains_packed_row_decoder() {
    let bound = gathered_matmul_op(1, 3, 4, 256);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4K);
    let kernel = emit_with_uniform_expert_source(
        &bound,
        NumericPolicy::default(),
        &EmitKnobs::default(),
        weight_node,
        Codec::Q4K,
    )
    .expect("emits uniform expert source kernel");
    assert!(kernel.source.contains("q4k_pair_dot("));
    assert_eq!(
        kernel
            .source
            .matches("mixed_expert_element_from_offset(")
            .count(),
        1,
        "uniform lowering keeps only the shared helper declaration"
    );
    assert!(
        kernel
            .source
            .contains("expert_descriptors[expert_route_index[q]]")
    );
}

#[cfg(all(
    not(feature = "metal-gathered-packed-row"),
    not(feature = "metal-tiled-gemm")
))]
#[test]
fn flattened_selected_axis_gathered_q4k_matmul_is_not_row_blocked_without_feature() {
    // `[sequence = 1, selected = 2]` flattened to two rows has the same
    // physical `[2, d_in]` activation shape as a two-token gather. Each
    // row may name a different expert, so it cannot reuse the packed
    // multi-row body's one weight row across its activation group.
    let flattened_sequence_selected = 2;
    let bound = gathered_matmul_op(flattened_sequence_selected, 3, 4, 256);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4K);

    assert_eq!(
        classify_packed_row_block(
            &bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &EmitKnobs::default()
        )
        .err(),
        Some(PackedRowBlockRejection::GatheredOperand),
        "flattened selected rows may route to different expert slabs, so the packed multi-row body must not share one weight row"
    );
}

#[cfg(feature = "metal-gathered-packed-row")]
#[test]
fn flattened_selected_axis_below_the_tiled_minimum_adds_each_rows_expert_base_in_the_single_row_body()
 {
    let bound = gathered_matmul_op(2, 3, 4, 256);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4K);
    let codecs = bound.operand_formats().collect::<Vec<_>>();

    assert!(
        classify_packed_row_block(&bound, &codecs, &EmitKnobs::default()).is_ok(),
        "the opt-in gathered packed-row body must admit multiple selected rows"
    );

    let source = emit(&bound, NumericPolicy::default())
        .expect("emits gathered packed-row source")
        .source;
    // two selected rows sit below the tiled minimum, so
    // `routed_axes_leave_one_token_row` collapses them to single-row matvecs
    // (token axes empty, `selected` folded into the feature rows), each row
    // adding its own expert's slab offset to `weight_base[q]`.
    assert!(
        !source.contains("token_first = token_group"),
        "routed rows below the tiled minimum take the single-row body, not the multi-row token split:\n{source}"
    );
    assert!(
        source.contains("weight_base[q] += fetched0 * u.gather_element_stride[0]"),
        "each feature row must add its own routed expert's slab offset:\n{source}"
    );
    assert_eq!(
        source.matches("long fetched0").count(),
        1,
        "the route must be resolved ONCE per feature row's expert fetch, not once per reduce step:\n{source}"
    );
    assert!(
        source.contains("blk_ptr[q] += blk_step"),
        "the routed weight still streams through the row-blocked block reader:\n{source}"
    );
}

/// The multi-token split of the gathered packed-row body is reached once the
/// routed rows fill the tiled minimum AND the tiled GEMM declines the codec
/// (`EmitKnobs::tiled_gemm_disable`, the same-binary off switch): the token
/// axis stays `selected`, `d_out` is the feature axis, each token slot's
/// expert base is its own value and the route is fetched once.
#[cfg(all(feature = "metal-gathered-packed-row", feature = "metal-tiled-gemm"))]
#[test]
fn routed_rows_at_the_tiled_minimum_gather_expert_base_once_per_token_when_tiled_is_off() {
    let selected = crate::sized::TILED_GEMM_MIN_TOKENS as u32;
    let rows = 4u32;
    let bound = gathered_matmul_op(selected, 3, rows, 256);
    let weight_node = bound.operands()[0].0;
    let codec = Codec::Q4K;
    let bound = reading_packed(bound, weight_node, codec);
    let knobs = EmitKnobs::default().with_tiled_gemm_disable(vec![codec]);

    let block =
        classify_packed_row_block(&bound, &bound.operand_formats().collect::<Vec<_>>(), &knobs)
            .expect("routed rows at the tiled minimum classify as a multi-row packed block");
    let feature_total: u64 = block
        .feature_axes
        .iter()
        .map(|&axis| bound.extents[axis as usize])
        .product();
    assert_eq!(
        packed_row_block_token_total(&block, &bound.extents),
        u64::from(selected)
    );
    assert_eq!(
        feature_total,
        u64::from(rows),
        "one weight row per d_out per token slot"
    );

    let source = emit_with_knobs(&bound, NumericPolicy::default(), &knobs)
        .expect("emits the multi-row gathered packed-row source")
        .source;
    assert!(
        source.contains("token_first = token_group"),
        "the token/feature split must reach the emitted multi-row body:\n{source}"
    );
    assert!(
        source.contains("weight_expert_base"),
        "each token slot's expert base must be its own value, not shared:\n{source}"
    );
    assert_eq!(
        source.matches("long fetched0").count(),
        1,
        "the route must be resolved ONCE per token slot, not once per feature row:\n{source}"
    );
}

/// Bytes proof for ROW 536/537's routed-expert regression, below the tiled
/// minimum: 8 selected experts collapse (`routed_axes_leave_one_token_row`)
/// to single-row matvecs, so the classifier's own output folds `selected`
/// into the feature rows (`feature_total` 8 * 512, `token_total` 1) and the
/// dispatch reads `feature_total * token_total` = 8 * 512 weight rows, each
/// selected expert's slab exactly once. The DENSE decode matvec of the same
/// `[rows=512, k=2048]` weight reads exactly 512 rows, one token, so the
/// gather scales row reads by exactly 8x. The multi-token split of the same
/// invariant, at or above the minimum, is
/// [`routed_rows_at_the_tiled_minimum_gather_expert_base_once_per_token_when_tiled_is_off`].
#[cfg(feature = "metal-gathered-packed-row")]
#[test]
fn routed_rows_below_the_tiled_minimum_read_each_selected_experts_slab_once_as_single_row_matvecs()
{
    let selected = 8u32;
    let experts = 16u32;
    let rows = 512u32;
    let k = 2048u32;

    let gathered = gathered_matmul_op(selected, experts, rows, k);
    let gathered_weight = gathered.operands()[0].0;
    let gathered = reading_packed(gathered, gathered_weight, Codec::Q4K);
    let gathered_block = classify_packed_row_block(
        &gathered,
        &gathered.operand_formats().collect::<Vec<_>>(),
        &EmitKnobs::default(),
    )
    .expect("the gathered decode matvec shape classifies as packed-row");
    let gathered_feature_total: u64 = gathered_block
        .feature_axes
        .iter()
        .map(|&axis| gathered.extents[axis as usize])
        .product();
    let gathered_token_total = packed_row_block_token_total(&gathered_block, &gathered.extents);

    assert_eq!(
        gathered_feature_total,
        u64::from(selected) * u64::from(rows),
        "8 selected experts sit below the tiled minimum, so the classifier folds the selected axis into \
         the feature rows: one weight row per (selected, d_out) pair, each on its own expert"
    );
    assert_eq!(
        gathered_token_total, 1,
        "the routed rows collapse to single-row matvecs: no activation group shares a weight row"
    );
    let gathered_row_reads = gathered_feature_total * gathered_token_total;
    assert_eq!(
        gathered_row_reads,
        u64::from(selected) * u64::from(rows),
        "total row reads across the whole dispatch: each of the 8 selected experts' \
         512 rows, exactly once -- not selected*sequence*d_out re-fetches per output element"
    );

    let dense = matmul_op(1, k, rows);
    let dense_weight = dense.operands()[0].0;
    let dense = reading_packed(dense, dense_weight, Codec::Q4K);
    let dense_block = classify_packed_row_block(
        &dense,
        &dense.operand_formats().collect::<Vec<_>>(),
        &EmitKnobs::default(),
    )
    .expect("the dense decode matvec of the identical [rows, k] shape classifies as packed-row");
    let dense_feature_total: u64 = dense_block
        .feature_axes
        .iter()
        .map(|&axis| dense.extents[axis as usize])
        .product();
    let dense_token_total = packed_row_block_token_total(&dense_block, &dense.extents);
    let dense_row_reads = dense_feature_total * dense_token_total;

    assert_eq!(
        dense_row_reads,
        u64::from(rows),
        "the dense kernel for the identical weight shape reads 512 rows, one token"
    );
    assert_eq!(
        gathered_row_reads / dense_row_reads,
        u64::from(selected),
        "gathering 8 experts must scale row reads by exactly 8x over the dense baseline, \
         not by selected*sequence*d_out/rows (the 39x-class blowup this fix removes)"
    );
}

/// `classify_packed_row_block` now admits [`Codec::Q4_0`] the same way it
/// admits [`Codec::Q8_0`] (`emit_and_classify.rs`'s whitelist match):
/// `Q4_0`'s own block is 32 elements, and eight contiguous real blocks span
/// exactly the same 256-element byte span one K-quant super-block occupies,
/// so `block_super_element_msl` emulates the super-block-relative read this
/// path needs instead of falling back to the fully generic per-element
/// accessor. `matmul_op`'s reduce is a plain product (`Add` of `Multiply`),
/// so [`push_packed_row_blocked_body`]'s `Codec::Q4_0 if is_plain_product_
/// reduce` arm fires and the body calls the batched `q4_0_pair_dot`, not
/// the per-element `q4_0_super_element` this test asserted before
/// perf/q4_0-pair-dot landed the batched arm -- see
/// [`push_packed_row_blocked_body_emits_a_q4_0_row_blocked_kernel`] below
/// for the emitter-level half of this proof.
#[test]
fn q4_0_codec_takes_the_row_blocked_path_at_a_256_extent() {
    let bound = matmul_op(4, 256, 5);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4_0);

    assert!(
        classify_packed_row_block(
            &bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &EmitKnobs::default()
        )
        .is_ok(),
        "Q4_0 must be admitted by codec now that block_super_element_msl emulates its super-block read"
    );
    assert!(
        packed_row_block_lowered(&bound, &EmitKnobs::default())
        .is_some(),
        "packed_row_block must agree with classify_packed_row_block's own admission"
    );

    let source = emit(&bound, NumericPolicy::default())
        .expect("emits")
        .source;
    // `metal-q4_0-native` (part of `metal`) takes priority over the batched
    // `q4_0_pair_dot` arm for a plain-product reduce -- see
    // `push_q4_0_native_body`'s own doc. Under that feature this same
    // matmul renders ggml's own inline dot (`sumy * -8.0f`), not a call to
    // the named accessor, so the assertion below is feature-conditional
    // rather than a second copy of this whole test.
    if q4_0_native_body_selected() {
        assert!(
            source.contains("sumy * -8.0f"),
            "metal-q4_0-native must render ggml's inline nibble dot for a plain-product Q4_0 matmul:\n{source}"
        );
        assert!(
            !source.contains("q4_0_pair_dot(blk") && !source.contains("q4_0_super_element(blk"),
            "metal-q4_0-native must fully replace both the pair-dot and per-element accessors:\n{source}"
        );
    } else {
        assert!(
            source.contains("q4_0_pair_dot(blk"),
            "a plain-product row-blocked Q4_0 weight must call the batched pair-dot accessor:\n{source}"
        );
        assert!(
            !source.contains("q4_0_super_element(blk"),
            "the batched arm must fully replace the per-element accessor for a plain product:\n{source}"
        );
        assert!(
            !source.contains("sumy * -8.0f"),
            "the native inline dot must not render when another body owns the geometry:\n{source}"
        );
    }
    assert_split_k_combine_rendered(&source);
    assert!(
        !source.contains("q4k_run8(blk")
            && !source.contains("q5k_value(blk")
            && !source.contains("q6k_value(blk"),
        "a Q4_0 weight must never emit a K-quant row-blocked unpack call:\n{source}"
    );
}

/// Companion to [`q4_0_codec_takes_the_row_blocked_path_at_a_256_extent`]:
/// proves the per-element `q4_0_super_element` fallback still fires for a
/// reduce shape `is_plain_product_reduce` does not cover (`Maximum` here,
/// not `Add` of a bare `Multiply`) -- the same "batched arm is conditional,
/// not absolute" proof the K-quant codecs' own fallback arms rely on.
#[test]
fn q4_0_codec_falls_back_to_per_element_for_a_non_plain_product_reduce() {
    let bound = matmul_op_with_reduce(4, 256, 5, ScalarOp::Maximum);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4_0);

    let source = emit(&bound, NumericPolicy::default())
        .expect("emits")
        .source;
    assert!(
        source.contains("q4_0_super_element(blk"),
        "a non-plain-product Q4_0 reduce must keep the per-element accessor:\n{source}"
    );
    assert!(
        !source.contains("q4_0_pair_dot(blk"),
        "the batched arm requires is_plain_product_reduce and must not fire here:\n{source}"
    );
}

/// Same landmine `q4_0_codec_never_takes_the_row_blocked_path_even_at_a_256_extent`
/// closes, proven for BOTH half-precision codecs at once: a half-precision
/// weight is not a K-quant, so an op the scalar run body does not render (a
/// `Maximum` reduce) must reject via `BlockBodyNotRendered` and render through
/// the generic per-element accessor -- the kernel's rendered `packed_element_0` accessor for the format -- never the row-blocked path's
/// `q4k_run8`/`q5k_value`/`q6k_value` calls.
#[proxima::test]
#[case::float16(Codec::Float16, "packed_element_0(in0, ")]
#[case::bfloat16(Codec::BFloat16, "packed_element_0(in0, ")]
async fn half_precision_codec_outside_the_run_body_never_takes_a_k_quant_row_blocked_path(
    #[case] codec: Codec,
    #[case] expected_read: &str,
) {
    let bound = matmul_op_with_reduce(4, 256, 5, ScalarOp::Maximum);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, codec);

    assert_eq!(
        classify_packed_row_block(
            &bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &EmitKnobs::default()
        )
        .err(),
        Some(PackedRowBlockRejection::BlockBodyNotRendered),
        "{codec:?} at a non-plain-product reduce must be rejected by the run body's own gate"
    );
    assert!(
        packed_row_block_lowered(&bound, &EmitKnobs::default())
        .is_none(),
        "packed_row_block must agree with classify_packed_row_block's own rejection"
    );

    let source = emit(&bound, NumericPolicy::default())
        .expect("emits")
        .source;
    assert!(
        source.contains(expected_read),
        "a {codec:?} weight must render through its own generic per-element accessor:\n{source}"
    );
    assert!(
        !source.contains("q4k_run8(blk")
            && !source.contains("q5k_value(blk")
            && !source.contains("q6k_value(blk"),
        "a {codec:?} weight must never emit a K-quant row-blocked unpack call:\n{source}"
    );
}

#[test]
fn q4k_row_blocked_non_add_reduce_keeps_the_per_element_path() {
    // Same fused `weight * activation` body as the matmul shape above,
    // but `Maximum` in place of `Add` — the identity
    // `sum_j (scale*nibble_j - min)*act_j == scale*sum(...) - min*sum(...)`
    // does not hold under `max`, so this must fall back to dequantizing
    // per element exactly as before this landing.
    let bound = matmul_op_with_reduce(4, 256, 5, ScalarOp::Maximum);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4K);

    assert!(
        packed_row_block_lowered(&bound, &EmitKnobs::default())
        .is_some(),
        "test fixture must actually take the row-blocked path for this assertion to mean anything"
    );

    let source = emit(&bound, NumericPolicy::default())
        .expect("emits")
        .source;
    assert!(
        !source.contains("raw_acc"),
        "a Maximum reduce must never take the scale-deferred path, its identity does not hold under max:\n{source}"
    );
    assert!(
        source.contains("hdr.scale * levels[j] - hdr.minimum"),
        "a Maximum reduce must keep dequantizing per element:\n{source}"
    );
    assert!(
        source.contains("q4k_header hdr = "),
        "the per-element dequant reads hdr, so the kernel must declare it or the Metal compile fails:\n{source}"
    );
}

/// The smallest activation-row count the tiled path admits: every fixture that asserts the tiled
/// path rather than the row-blocked one reads the build's own threshold instead of a literal.
#[cfg(feature = "metal-tiled-gemm")]
pub(super) const TILED_ADMITTED_TOKENS: u32 = crate::sized::TILED_GEMM_MIN_TOKENS as u32;

/// a feature extent that fills the configured tile's `block_m`; any smaller extent clamps the tile
/// below the geometry the mm layout requires.
#[cfg(feature = "metal-tiled-gemm")]
pub(super) const TILED_FULL_TILE_FEATURES: u32 = TiledGemmTile::CONFIGURED.block_m as u32;

/// Batch depth that fills the dense tile grid to the build's own minimum, so a one-tile fixture is
/// admitted by the grid gate (`DenseBatchedGemmRejection::GridBelowMinimum`) the way a real batched
/// product is.
#[cfg(feature = "metal-tiled-gemm")]
pub(super) const TILED_ADMITTED_BATCH: u32 = crate::sized::DENSE_TILED_MIN_THREADGROUPS as u32;

#[cfg(any(feature = "metal-tiled-gemm", feature = "metal-grouped-gemm"))]
pub(super) fn default_dequant_target() -> FloatLayout {
    GroupedGemmFormats::granted_by(&crate::msl::with_contraction_grants_for(
        proxima_tensor::Executes::BASE,
        &crate::msl::EmitKnobs::default(),
    ))
    .expect("the metal grant names a scalar mma operand")
    .dequant_out
}

#[cfg(feature = "metal-tiled-gemm")]
pub(super) fn default_weight_stage_bytes() -> u64 {
    layout_render::hardware_stage_type(&default_dequant_target())
        .expect("the default dequant target has a hardware type")
        .bytes
}

#[cfg(any(feature = "metal-tiled-gemm", feature = "metal-grouped-gemm"))]
pub(super) fn widened_scalar_codec() -> Codec {
    let target = default_dequant_target();
    Codec::ALL
        .into_iter()
        .find(|codec| {
            matches!(
                tiled_decode(*codec).map(|decode| decode.source),
                Some(DecodeSource::Scalar(stored)) if !stored.same_format(&target)
            )
        })
        .expect("a flat scalar codec other than the dequant target is described")
}

/// Same shape as [`matmul_op`] (`lhs=[features,k]` weight,
/// `rhs=[k,tokens]` activation), but with the out_map listing the TOKEN
/// axis before the feature axis -- `output_axes = [1, 0]` instead of
/// `matmul_op`'s `[0, 1]`. This is the convention every real matmul in
/// `proxima-tensor/src/spec.rs` follows (`"sg->sdg"`, `"so->sugdo"`,
/// ...: token/sequence letters listed first, the weight's own letters
/// last) and [`lowered_tiled_block`]'s own doc names as load-bearing for
/// `native_packed_layout`'s packed-stride reconstruction — `matmul_op`'s
/// own `[0, 1]` order fails that check by construction, so the tiled
/// path needs its own fixture rather than reusing `matmul_op` (which
/// several PRE-EXISTING structural tests already pin to its current
/// order).
pub(crate) fn tiled_gemm_op(tokens: u32, k: u32, features: u32) -> BoundOp {
    let mut program = Vec::new();
    let lhs = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(features), Extent::Static(k)],
            name: None,
        },
    );
    let rhs = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(k), Extent::Static(tokens)],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (lhs, IndexMap::Affine(map::projection(3, &[0, 2]))),
                (rhs, IndexMap::Affine(map::projection(3, &[2, 1]))),
            ],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[1, 0])),
            keep: Keep::Reduce,
            name: Some("tiled_gemm".into()),
        }),
    );
    let shapes = infer(&program, &[]).expect("tiled gemm op infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("tiled gemm op lowers")
    .into_iter()
    .next()
    .expect("one fused bound emitted")
}

/// Same fused body as [`matmul_op`], but a 3-output-axis shape (`h`, `d`
/// weight-owned, `s` activation-owned) mirroring the multi-head Q/K/V
/// projections `proxima-tensor/src/spec.rs`'s `"ihd->shdi"` pattern
/// takes — `lowered_tiled_block`'s own doc names this the documented
/// scope limit (ROW 107), not a silent gap: [`push_tiled_gemm_body`]
/// only understands a 2-D tile, so this shape must always stay on the
/// row-blocked path regardless of token count.
#[cfg(feature = "metal-tiled-gemm")]
fn multi_head_matmul_op(seq: u32, heads: u32, head_dim: u32, embed: u32) -> BoundOp {
    let mut program = Vec::new();
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(seq), Extent::Static(embed)],
            name: None,
        },
    );
    // Real weight layout: heads outermost, head_dim next, embed (the
    // reduce dim) innermost -- `classify_packed_row_block` requires the
    // packed operand's reduce-dim stride to be exactly 1
    // (`NonUnitWeightStride`), the same contiguity every real
    // `attn_q`/`attn_k`/`attn_v` GGUF weight has. The original
    // `[embed, heads, head_dim]` shape put the reduce dim OUTERMOST
    // (stride `heads * head_dim`), which is not a layout any real packed
    // weight ever takes -- `classify_packed_row_block` correctly declines
    // it (`NonUnitWeightStride { stride: 1024 }`), so the fixture never
    // reached the row-blocked gate this test means to exercise.
    let weight = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![
                Extent::Static(heads),
                Extent::Static(head_dim),
                Extent::Static(embed),
            ],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (weight, IndexMap::Affine(map::projection(4, &[1, 2, 3]))),
                (activation, IndexMap::Affine(map::projection(4, &[0, 3]))),
            ],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(4, &[0, 1, 2, 3])),
            // `[token, head_dim, heads]` -- head_dim BEFORE heads, the
            // reverse of the weight's own outer-to-inner nesting (heads
            // outer, head_dim inner). This is the genuinely
            // non-contiguous multi-feature-axis shape
            // `lowered_tiled_block`'s axis-group fold still declines:
            // reversing the declared order breaks `axes_fold_contiguously`
            // for the feature group even though each axis individually is
            // weight-owned -- unlike the NATURAL `[token, heads, head_dim]`
            // order, which folds contiguously and (correctly, since
            // ROW 114) now admits the tiled-GEMM path.
            out_map: IndexMap::Affine(map::projection(4, &[0, 2, 1])),
            keep: Keep::Reduce,
            name: Some("multi_head_matmul".into()),
        }),
    );
    let shapes = infer(&program, &[]).expect("multi-head matmul infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("multi-head matmul lowers")
    .into_iter()
    .next()
    .expect("one fused bound emitted")
}

/// The REAL node-139-shaped ("score", this repo's own admitted
/// census) dense (unquantized) batched matmul: `[token, feature, batch,
/// reduce] -> [token, feature, batch]`, weight (operand 0) reading
/// `(feature, batch, reduce)`, other (operand 1) reading `(token, batch,
/// reduce)` -- a real stride on `batch` for BOTH operands (no broadcast),
/// the exact shape `lowered_dense_batched_block` reads as one row
/// axis, one column axis, one batch axis.
#[cfg(feature = "metal-tiled-gemm")]
pub(super) fn dense_batched_score_shaped_op(
    token: u32,
    feature: u32,
    batch: u32,
    reduce_len: u32,
) -> BoundOp {
    dense_batched_score_shaped_op_with_operand_order(token, feature, batch, reduce_len, false)
}

#[cfg(feature = "metal-tiled-gemm")]
fn dense_batched_score_shaped_op_with_operand_order(
    token: u32,
    feature: u32,
    batch: u32,
    reduce_len: u32,
    reversed: bool,
) -> BoundOp {
    let mut program = Vec::new();
    let weight_input = Op::Input {
        dtype: DType::FLOAT32,
        shape: vec![
            Extent::Static(feature),
            Extent::Static(batch),
            Extent::Static(reduce_len),
        ],
        name: None,
    };
    let other_input = Op::Input {
        dtype: DType::FLOAT32,
        shape: vec![
            Extent::Static(token),
            Extent::Static(batch),
            Extent::Static(reduce_len),
        ],
        name: None,
    };
    let (weight, other) = if reversed {
        let other = append(&mut program, other_input);
        let weight = append(&mut program, weight_input);
        (weight, other)
    } else {
        let weight = append(&mut program, weight_input);
        let other = append(&mut program, other_input);
        (weight, other)
    };
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: if reversed {
                vec![
                    (other, IndexMap::Affine(map::projection(4, &[0, 2, 3]))),
                    (weight, IndexMap::Affine(map::projection(4, &[1, 2, 3]))),
                ]
            } else {
                vec![
                    (weight, IndexMap::Affine(map::projection(4, &[1, 2, 3]))),
                    (other, IndexMap::Affine(map::projection(4, &[0, 2, 3]))),
                ]
            },
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(4, &[0, 1, 2, 3])),
            out_map: IndexMap::Affine(map::projection(4, &[0, 1, 2])),
            keep: Keep::Reduce,
            name: Some("dense_batched_score".into()),
        }),
    );
    let shapes = infer(&program, &[]).expect("dense batched score op infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("dense batched score op lowers")
    .into_iter()
    .next()
    .expect("one fused bound emitted")
}

/// Dumps the dense-batched (`score_even`/`score_odd`) copy-out loop's
/// emitted MSL, at the real gemma4-E2B weather-prompt shape
/// (`feature_extent=576 token_extent=563 batch_extent=8
/// reduction_k=128`, batch-innermost -- `DIRECT_STORE` never engages for
/// this layout), to `PROXIMA_STAGE_DUMP_DIR` when that env var is set -- a
/// no-op assertion-only pass otherwise, mirroring
/// `wide_weight_stage_msl_dump_for_the_real_q4_0_shape`'s own dump
/// convention so the rewritten copy-out loop's IR can be inspected directly
/// (`xcrun -O2 -S -emit-llvm`) rather than only measured through the
/// byte-parity tests.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn dense_batched_restage_msl_dump_for_the_real_weather_score_shape() {
    let bound = dense_batched_score_shaped_op(563, 576, 8, 128);
    let source = emit_with_knobs(
        &bound,
        NumericPolicy::llama_relaxed(),
        &EmitKnobs::default().with_tiled_gemm_dense(true),
    )
    .expect("emits")
    .source;
    assert!(
        source.contains("out_offset_base"),
        "rewritten copy-out loop must hoist the batch/base offset out of the per-element loop"
    );
    if let Ok(dir) = std::env::var("PROXIMA_STAGE_DUMP_DIR") {
        std::fs::write(format!("{dir}/dense_score_weather.metal"), &source)
            .expect("writes the dense score MSL dump");
    }
}

/// The dense weight-staging loop at the router's shape (`[1000 tokens, 32
/// features]` over a 1024 reduction): every guarded global load lands in a
/// register array first, then the array is stored to the tile in the same k
/// order, so the accumulation order the `simdgroup` multiply sees is the one
/// the serial staging loop fed it. The partial-tile guard is kept per load.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn dense_weight_staging_loads_a_register_array_before_the_tile_stores() {
    let bound = dense_batched_score_shaped_op(1000, 32, 1, 1024);

    let source = emit_with_knobs(
        &bound,
        NumericPolicy::llama_relaxed(),
        &EmitKnobs::default()
            .with_tiled_gemm_dense(true)
            .with_coord_index32(false),
    )
    .expect("emits")
    .source;

    let block_k = crate::sized::TILED_GEMM_BLOCK_K;
    assert!(
        source.contains("simdgroup_float8x8"),
        "the dense GEMM body must render\n{source}"
    );
    assert!(
        source.contains(&format!("float w_regs[{}];", block_k / 2)),
        "{source}"
    );
    assert!(
        source.contains(
            "w_regs[w_k] = (k0 + w_part_k + w_k < u.reduction_total) ? in0[w_element] : 0.0f;"
        ),
        "the partial-k guard stays per load\n{source}"
    );
    assert!(source.contains(&format!(
        "weight_tile[w_row * {block_k} + w_part_k + w_k] = w_regs[w_k];"
    )));
    assert!(
        !source.contains("long w_off = row_base"),
        "the serial per-element staging is gone"
    );
    let guarded_loop = &source[source
        .rfind("for (; k0 < ")
        .expect("the guarded k-loop renders")..];
    let loads = guarded_loop
        .find("w_regs[w_k] = (k0")
        .expect("register loads render");
    let stores = guarded_loop
        .find("= w_regs[w_k];")
        .expect("tile stores render");
    assert!(
        loads < stores,
        "all loads are issued before the first tile store"
    );
    assert!(
        source.matches(FULL_UNROLL).count() >= 2,
        "both staging loops unroll"
    );
}

/// The router's dense MMA staging (`ffn_gate_inp`: a BF16 weight, an f32 activation, 2048-long
/// reduction): all 128 threads take part (two per weight row, 16 contiguous K elements each),
/// the run is read as `uint4` vectors and decoded in registers, and the activation is read as
/// one `float2x4`. The scalar per-element read stays as the guarded fallback, so the tile values are
/// those of the one-thread-per-row loop.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn dense_weight_staging_uses_every_thread_and_wide_loads_for_the_router_shape() {
    let bound = dense_batched_score_shaped_op_with_operand_order(512, 256, 1, 2048, true);
    let bound = reading_packed(bound.clone(), bound.operands()[1].0, Codec::BFloat16);
    let source = emit_with_knobs(
        &bound,
        NumericPolicy::llama_relaxed(),
        &EmitKnobs::default().with_tiled_gemm_dense(true),
    )
    .expect("emits")
    .source;

    let block_m = crate::sized::TILED_GEMM_BLOCK_M;
    let threads = TILED_GEMM_NSG as u64 * SIMD_WIDTH;
    assert_eq!(threads / block_m, 2, "two threads share a weight row");
    assert!(source.contains("long w_row = tiitg / 2;"), "{source}");
    assert!(
        !source.contains(&format!(
            "for (long w_row = tiitg; w_row < {block_m}; w_row += {threads})"
        )),
        "no thread idles through a strided row loop\n{source}"
    );
    assert!(source.contains("uint4 w_vec[2];"), "{source}");
    assert!(
        source.contains("w_vec[vec] = ((device const uint4 *)w_run)[vec];"),
        "{source}"
    );
    let decode = format!(
        "omega_dense_run_{}",
        crate::identity::description_fingerprint(&FloatLayout::BF16)
    );
    assert!(
        source.contains(&format!(
            "w_regs[0] = {decode}(((w_vec[0][0] >> 0u) & 0xffffu));"
        )),
        "{source}"
    );
    assert!(
        source.contains(&format!(
            "w_regs[1] = {decode}(((w_vec[0][0] >> 16u) & 0xffffu));"
        )),
        "the second element of a word shifts, in the codec's k order\n{source}"
    );
    assert!(
        source.contains(&layout_render::layout_load_msl(FloatLayout::BF16, &decode)),
        "the decode is the layout renderer's text, spliced once\n{source}"
    );
    assert_eq!(
        source
            .matches(&format!("static inline float {decode}("))
            .count(),
        1
    );
    assert!(
        !source.contains("bf16_element(in1"),
        "no hand-listed accessor in the stage\n{source}"
    );
    assert!(
        source.contains("float2x4 a_value = *((device const float2x4 *)("),
        "{source}"
    );
    assert!(
        source.contains(&format!(
            "{decode}(((uint)in1[w_element * 2 + 0] << 0u) | ((uint)in1[w_element * 2 + 1] << 8u))"
        )),
        "the guarded per-element read assembles the code and decodes it the same way\n{source}"
    );
    if let Ok(dir) = std::env::var("PROXIMA_STAGE_DUMP_DIR") {
        std::fs::write(format!("{dir}/dense_router_wide_stage.metal"), &source)
            .expect("writes the router MSL dump");
    }
}

/// The wide stage is derived from the weight's numeric description, so a second one-element float
/// codec takes it with no new rule: f16 binds as bytes like every packed operand, is two bytes,
/// and decodes through the helper rendered from its own layout, distinct from bf16's.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn dense_weight_staging_wide_path_is_derived_for_an_f16_weight_too() {
    let bound = dense_batched_score_shaped_op_with_operand_order(512, 256, 1, 2048, true);
    let bound = reading_packed(bound.clone(), bound.operands()[1].0, Codec::Float16);
    let source = emit_with_knobs(
        &bound,
        NumericPolicy::llama_relaxed(),
        &EmitKnobs::default().with_tiled_gemm_dense(true),
    )
    .expect("emits")
    .source;

    let weight_layout = FloatLayout::F16;
    let decode = format!(
        "omega_dense_run_{}",
        crate::identity::description_fingerprint(&weight_layout)
    );
    let bf16_decode = format!(
        "omega_dense_run_{}",
        crate::identity::description_fingerprint(&FloatLayout::BF16)
    );
    assert_ne!(decode, bf16_decode, "each layout renders its own helper");
    assert!(
        source.contains("device const uchar* in1"),
        "every packed operand binds bytes\n{source}"
    );
    assert!(source.contains("uint4 w_vec[2];"), "{source}");
    assert!(
        source.contains(&format!(
            "device const uchar *w_run = in1 + row_base * {};",
            weight_layout.width() / 8
        )),
        "a byte binding is addressed in bytes, two per f16 element\n{source}"
    );
    assert!(
        source.contains(&format!(
            "w_regs[15] = {decode}(((w_vec[1][3] >> 16u) & 0xffffu));"
        )),
        "{source}"
    );
    assert!(
        source.contains(&layout_render::layout_load_msl(weight_layout, &decode)),
        "{source}"
    );
    assert!(
        source.contains(&format!(
            "((uint)in1[w_element * {} + 0] << 0u)",
            weight_layout.width() / 8
        )),
        "the fallback assembles the code from bytes\n{source}"
    );
}

/// Coordinator-required proof (2026-09-27 mid-task addition, updated when
/// `tiled_gemm_dense` flipped to default-on): a small
/// assertion-bearing test, run against THIS tree's own `classify_dense_
/// batched_gemm`, that the dense-batched admission count is nonzero with the
/// switch on (either unset, the new default, or explicit `"1"`) and exactly
/// zero with it explicitly disabled (`"0"`) -- the same property
/// a real 510-token prefill run shows
/// (`admitted=true` count 210 on, 0 off), reproduced here as a fast,
/// deterministic, GPU-free unit test rather than only a captured log.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn dense_batched_gemm_admission_is_switch_gated() {
    let shapes: &[(u32, u32, u32, u32)] = &[
        (510, 512, 8, 128),
        (TILED_ADMITTED_TOKENS, 32, TILED_ADMITTED_BATCH, 128),
        (TILED_ADMITTED_TOKENS + 32, 96, TILED_ADMITTED_BATCH, 256),
    ];

    let count_admitted = |knobs: &EmitKnobs| -> usize {
        shapes
            .iter()
            .filter(|&&(token, feature, batch, reduce_len)| {
                let bound = dense_batched_score_shaped_op(token, feature, batch, reduce_len);
                let codecs = bound.operand_formats().collect::<Vec<_>>();
                let BoundOpKind::Reduce {
                    ref output_axes, ..
                } = bound.kind
                else {
                    panic!("dense_batched_score_shaped_op always builds a Keep::Reduce fold")
                };
                dense_block_with_reason(
                    &bound,
                    &codecs,
                    NumericPolicy::llama_relaxed(),
                    output_axes,
                    knobs,
                )
                .is_ok()
            })
            .count()
    };

    let admitted_on = count_admitted(&EmitKnobs::default().with_tiled_gemm_dense(true));
    assert!(
        admitted_on > 0,
        "tiled_gemm_dense=true must admit at least one of the real score-shaped ops"
    );
    assert_eq!(
        admitted_on,
        shapes.len(),
        "every one of these no-broadcast-batch score-shaped ops must admit when the switch is on"
    );

    let admitted_default = count_admitted(&EmitKnobs::default());
    assert_eq!(
        admitted_default,
        shapes.len(),
        "the default knobs (tiled_gemm_dense on) must admit every one of these ops, same as explicit on"
    );

    let admitted_off = count_admitted(&EmitKnobs::default().with_tiled_gemm_dense(false));
    assert_eq!(
        admitted_off, 0,
        "tiled_gemm_dense=false must admit none of these ops (explicit disable)"
    );
}

/// Regression: `grid_threads`' own `Reduce` arm lost its
/// `lowered_dense_batched_block` check somewhere between the design session
/// that added it and the commit that landed the feature on main -- it
/// stayed in `tiled_gemm_threadgroup_width` (that function's own
/// `lowered_dense_batched_block` arm, just above), so a dense-admitted op fell
/// through to the `lowered_cooperative_dispatch` branch below and
/// dispatched `output_total * cooperative_reduce_width` threads (`feature *
/// token * batch * SIMD_WIDTH`) while the body still rendered
/// [`push_dense_batched_gemm_body`]'s tiled shape (`tile_index = gid /
/// block_threads`, masked only on the final write) -- thousands of times
/// more threadgroups than the real tile grid, each redundantly executing
/// the full tile-load-and-accumulate loop. Node-139 (score) and node-162
/// (value) shaped ops, this repo's own admitted-census shapes.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn dense_batched_gemm_grid_spec_matches_tiled_shape() {
    let cases: &[(&str, u32, u32, u32, u32)] = &[
        ("node139_score", 510, 512, 8, 128),
        ("node162_value", 510, 256, 8, 512),
    ];

    let knobs = EmitKnobs::default().with_tiled_gemm_dense(true);
    {
        for &(name, token, feature, batch, reduce_len) in cases {
            let bound = dense_batched_score_shaped_op(token, feature, batch, reduce_len);
            let codecs = bound.operand_formats().collect::<Vec<_>>();
            let BoundOpKind::Reduce {
                ref output_axes, ..
            } = bound.kind
            else {
                panic!("dense_batched_score_shaped_op always builds a Keep::Reduce fold")
            };
            let block = dense_block_with_reason(
                &bound,
                &codecs,
                NumericPolicy::llama_relaxed(),
                output_axes,
                &knobs,
            )
            .ok()
            .unwrap_or_else(|| panic!("{name} must admit to the dense-batched-gemm path"));
            let _ = block;
            let bound = lowered(&bound, NumericPolicy::llama_relaxed(), &knobs);

            let row_tiles = u64::from(feature).div_ceil(crate::sized::TILED_GEMM_BLOCK_M);
            let col_tiles = u64::from(token).div_ceil(crate::sized::TILED_GEMM_BLOCK_N);
            let block_threads = (TILED_GEMM_NSG as u64) * SIMD_WIDTH;
            let expected_threads = row_tiles * col_tiles * block_threads;
            let expected_threadgroups = row_tiles * col_tiles;
            let cooperative_fallback_threads =
                u64::from(feature) * u64::from(token) * u64::from(batch) * SIMD_WIDTH;

            let grid_threads_total = grid_threads(
                &bound,
                &codecs,
                NumericPolicy::llama_relaxed(),
                &knobs,
            )
            .unwrap_or_else(|err| panic!("{name}: grid_threads must not error: {err:?}"));
            assert_eq!(
                grid_threads_total, expected_threads,
                "{name}: grid_threads must dispatch the tiled-gemm x-count ({row_tiles} row \
                 tiles x {col_tiles} col tiles x {block_threads} threads = {expected_threads}), \
                 not the cooperative-reduce fallback (feature*token*batch*SIMD_WIDTH = \
                 {cooperative_fallback_threads})"
            );

            let (_, grid) = kernel_dispatch_shape(&bound, NumericPolicy::llama_relaxed(), &knobs)
                .unwrap_or_else(|err| {
                    panic!("{name}: kernel_dispatch_shape must not error: {err:?}")
                });
            assert_eq!(
                grid.threads, expected_threads,
                "{name}: GridSpec.threads mismatch"
            );
            assert_eq!(
                grid.threadgroup_width,
                Some(block_threads),
                "{name}: GridSpec.threadgroup_width must be TILED_GEMM_NSG * SIMD_WIDTH"
            );
            assert_eq!(
                grid.depth,
                u64::from(batch),
                "{name}: GridSpec.depth must carry the batch axes' flattened extent"
            );

            let dispatched_threadgroups = grid.threads / grid.threadgroup_width.unwrap_or(1);
            assert_eq!(
                dispatched_threadgroups, expected_threadgroups,
                "{name}: dispatched threadgroups (before the z/depth multiply) must equal the \
                 tile grid ({expected_threadgroups}), not a cooperative-reduce blowup"
            );
        }
    }
}

#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn programmable_tiled_float_storage_codec_pairs_admit_with_both_rewrites() {
    let bound = dense_batched_score_shaped_op(TILED_ADMITTED_TOKENS, 5, TILED_ADMITTED_BATCH, 16);
    let BoundOpKind::Reduce {
        ref output_axes, ..
    } = bound.kind
    else {
        panic!("dense fixture reduces")
    };
    for codecs in [
        [Some(Codec::BFloat16), Some(Codec::BFloat16)],
        [Some(Codec::BFloat16), Some(Codec::Float16)],
        [Some(Codec::Float16), Some(Codec::BFloat16)],
        [Some(Codec::Float16), None],
        [None, Some(Codec::BFloat16)],
    ] {
        let block = dense_block_with_reason(
            &bound,
            &codecs,
            NumericPolicy::llama_relaxed().with_input_rounding(true),
            output_axes,
            &EmitKnobs::default(),
        )
        .expect("supported float-storage codec pair admits");
        assert_eq!(block.weight_codec, codecs[0]);
        assert_eq!(block.other_codec, codecs[1]);
        assert_eq!(
            bound.extents[usize::from(block.token_axes[0])],
            u64::from(TILED_ADMITTED_TOKENS)
        );
    }

    let single_token = dense_batched_score_shaped_op(1, 5, 1, 16);
    let BoundOpKind::Reduce {
        ref output_axes, ..
    } = single_token.kind
    else {
        panic!("dense fixture reduces")
    };
    assert!(matches!(
        dense_block_with_reason(
            &single_token,
            &[None, Some(Codec::BFloat16)],
            NumericPolicy::llama_relaxed().with_input_rounding(true),
            output_axes,
            &EmitKnobs::default(),
        ),
        Err(DenseBatchedGemmRejection::LoweredFormRowwise)
    ));
}

#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn programmable_tiled_f16_renderer_uses_existing_float_tiles() {
    let bound = dense_batched_score_shaped_op(TILED_ADMITTED_TOKENS, 5, TILED_ADMITTED_BATCH, 16);
    let operands = bound.operands();
    let (first, second) = (operands[0].0, operands[1].0);
    let bound = reading_packed(
        reading_packed(bound.clone(), first, Codec::Float16),
        second,
        Codec::Float16,
    );

    let kernel = emit(&bound, NumericPolicy::llama_relaxed()).expect("F16 tiled kernel emits");

    assert!(
        kernel.source.contains("threadgroup float *weight_tile")
            || kernel.source.contains("threadgroup float weight_tile[")
    );
    assert!(
        kernel.source.contains("threadgroup float *act_tile")
            || kernel.source.contains("threadgroup float act_tile[")
    );
    assert!(!kernel.source.contains("threadgroup half"));
    assert!(
        kernel.source.contains("device const uchar* in0"),
        "{}",
        kernel.source
    );
    assert!(
        kernel
            .source
            .contains("((uint)in0[w_element * 2 + 0] << 0u)"),
        "{}",
        kernel.source
    );
    assert!(
        kernel.source.contains("packed_element_0(in1, "),
        "{}",
        kernel.source
    );
}

#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn programmable_tiled_unsupported_codec_is_rejected_by_dense_classifier() {
    let bound = dense_batched_score_shaped_op(TILED_ADMITTED_TOKENS, 5, TILED_ADMITTED_BATCH, 16);
    let BoundOpKind::Reduce {
        ref output_axes, ..
    } = bound.kind
    else {
        panic!("dense fixture reduces")
    };
    for codec in [Codec::Q4K, Codec::Q8_0] {
        let packed = lowered(
            &reading_packed(bound.clone(), bound.operands()[0].0, codec),
            NumericPolicy::llama_relaxed(),
            &EmitKnobs::default(),
        );
        assert!(matches!(
            dense_block_with_reason(
                &packed,
                &[Some(codec), None],
                NumericPolicy::llama_relaxed(),
                output_axes,
                &EmitKnobs::default(),
            ),
            Err(DenseBatchedGemmRejection::LoweredFormRowwise)
        ));
    }
    assert!(
        lowered_tiled_block(
            &bound,
            &[Some(Codec::BFloat16), Some(Codec::Float16)],
            output_axes,
            &EmitKnobs::default(),
        )
        .is_err()
    );
}

#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn programmable_tiled_ragged_k_and_feature_tail_keep_bounds_masks() {
    let bound = dense_batched_score_shaped_op(
        TILED_ADMITTED_TOKENS,
        5,
        TILED_ADMITTED_BATCH,
        (crate::sized::TILED_GEMM_BLOCK_K + 3) as u32,
    );
    let operands = bound.operands();
    let (first, second) = (operands[0].0, operands[1].0);
    let bound = reading_packed(
        reading_packed(bound.clone(), first, Codec::BFloat16),
        second,
        Codec::Float16,
    );

    let kernel = emit(
        &bound,
        NumericPolicy::llama_relaxed().with_input_rounding(true),
    )
    .expect("ragged float-storage dense emits");

    assert!(kernel.source.contains("simdgroup_bfloat8x8"));
    assert!(!kernel.source.contains("bf16_element(in"));
    assert!(
        kernel
            .source
            .contains("k0 + w_part_k + w_k < u.reduction_total")
    );
    assert!(kernel.source.contains("a_k_global < u.reduction_total"));
    assert!(kernel.source.contains("if (w_feat < feature_extent)"));
    assert!(
        kernel
            .source
            .contains("o_feat < feature_extent && o_tok < token_extent")
    );
}

#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn programmable_tiled_numeric_policy_requires_both_rewrites() {
    let bound = dense_batched_score_shaped_op(TILED_ADMITTED_TOKENS, 5, TILED_ADMITTED_BATCH, 16);
    let BoundOpKind::Reduce {
        ref output_axes, ..
    } = bound.kind
    else {
        panic!("dense fixture reduces")
    };
    let cases = [
        (NumericPolicy::bit_exact(), NumericRewrite::FmaContraction),
        (
            NumericPolicy::bit_exact().with_contraction(true),
            NumericRewrite::TreeReduce,
        ),
        (
            NumericPolicy::bit_exact().with_reassociation(true),
            NumericRewrite::FmaContraction,
        ),
    ];
    for (policy, rewrite) in cases {
        assert!(matches!(
            dense_block_with_reason(&bound, &[None, None], policy, output_axes, &EmitKnobs::default()),
            Err(DenseBatchedGemmRejection::NumericPolicyDenied(denied)) if denied == rewrite
        ));
        let kernel = emit(&bound, policy).expect("policy fallback emits");
        assert!(!kernel.source.contains("weight_tile"));
    }
    assert!(
        dense_block_with_reason(
            &bound,
            &[None, None],
            NumericPolicy::llama_relaxed(),
            output_axes,
            &EmitKnobs::default(),
        )
        .is_ok()
    );

    let packed = [Some(Codec::BFloat16), None];
    assert!(
        dense_block_with_reason(
            &bound,
            &packed,
            NumericPolicy::llama_relaxed(),
            output_axes,
            &EmitKnobs::default(),
        )
        .is_ok()
    );
    assert!(
        dense_block_with_reason(
            &bound,
            &packed,
            NumericPolicy::llama_relaxed().with_input_rounding(true),
            output_axes,
            &EmitKnobs::default(),
        )
        .is_ok()
    );

    let mixed = [Some(Codec::BFloat16), Some(Codec::Float16)];
    assert!(
        dense_block_with_reason(
            &bound,
            &mixed,
            NumericPolicy::llama_relaxed(),
            output_axes,
            &EmitKnobs::default(),
        )
        .is_ok()
    );
    assert!(
        dense_block_with_reason(
            &bound,
            &mixed,
            NumericPolicy::llama_relaxed().with_input_rounding(true),
            output_axes,
            &EmitKnobs::default(),
        )
        .is_ok()
    );
}

#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn programmable_tiled_grid_emit_and_cache_follow_one_admission() {
    let bound = dense_batched_score_shaped_op(TILED_ADMITTED_TOKENS, 5, TILED_ADMITTED_BATCH, 16);
    let (first, second) = (bound.operands()[0].0, bound.operands()[1].0);
    let bound = reading_packed(
        reading_packed(bound.clone(), first, Codec::BFloat16),
        second,
        Codec::Float16,
    );

    let admitted_policy = NumericPolicy::llama_relaxed().with_input_rounding(true);
    let admitted = emit(&bound, admitted_policy).expect("admitted emits");
    assert!(admitted.source.contains("simdgroup_bfloat8x8"));
    assert!(admitted.source.contains("as_type<bfloat>"));
    assert!(!admitted.source.contains("bf16_element(in"));
    assert_eq!(admitted.grid.depth, u64::from(TILED_ADMITTED_BATCH));
    let admitted_extras = metal_specialization(
        &lowered(&bound, admitted_policy, &ambient_knobs()),
        admitted_policy,
        &ambient_knobs(),
        &admitted.grid,
        FloatLayout::BF16,
        AttentionRowSchedule::legacy(),
    )
    .expect("admitted specialization resolves");
    assert!(admitted_extras.dense_batched_gemm_axes.is_some());
    let admitted_key =
        kernel_cache_key(&bound, admitted_policy).expect("admitted identity resolves");
    let f32_layout_key = kernel_cache_key_for_grid_with_layout(
        &bound,
        admitted_policy,
        &ambient_knobs(),
        &admitted.grid,
        FloatLayout::BF32,
        AttentionRowSchedule::legacy(),
    )
    .expect("explicit F32 identity resolves");
    assert_ne!(admitted_key, f32_layout_key);
    let plain_key =
        kernel_cache_key(&bound, NumericPolicy::llama_relaxed()).expect("plain identity resolves");
    assert_ne!(admitted_key, plain_key);

    let denied = emit(&bound, NumericPolicy::bit_exact()).expect("denied fallback emits");
    assert!(!denied.source.contains("weight_tile"));
    assert_eq!(denied.grid.depth, 1);
    assert!(
        !denied
            .grid
            .grid2d
            .is_some_and(|grid| grid.form == Grid2DForm::TileCoordinates)
    );
    let denied_extras = metal_specialization(
        &lowered(&bound, NumericPolicy::bit_exact(), &ambient_knobs()),
        NumericPolicy::bit_exact(),
        &ambient_knobs(),
        &denied.grid,
        FloatLayout::BF16,
        AttentionRowSchedule::legacy(),
    )
    .expect("denied specialization resolves");
    assert!(denied_extras.dense_batched_gemm_axes.is_none());
    let denied_key =
        kernel_cache_key(&bound, NumericPolicy::bit_exact()).expect("denied identity resolves");
    assert_ne!(admitted_key, denied_key);
}
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn programmable_tiled_classifier_follows_ownership_for_reversed_operand_order() {
    for reversed in [false, true] {
        let bound = dense_batched_score_shaped_op_with_operand_order(
            TILED_ADMITTED_TOKENS,
            5,
            TILED_ADMITTED_BATCH,
            16,
            reversed,
        );
        let BoundOpKind::Reduce {
            ref output_axes, ..
        } = bound.kind
        else {
            panic!("dense fixture reduces")
        };
        let weight_operand = usize::from(reversed);
        let activation_operand = 1 - weight_operand;
        for codecs in [
            [Some(Codec::BFloat16), Some(Codec::BFloat16)],
            [Some(Codec::BFloat16), Some(Codec::Float16)],
            [Some(Codec::Float16), Some(Codec::BFloat16)],
        ] {
            let block = dense_block_with_reason(
                &bound,
                &codecs,
                NumericPolicy::llama_relaxed().with_input_rounding(true),
                output_axes,
                &EmitKnobs::default(),
            )
            .expect("supported float-storage codec pair admits in either operand order");
            assert_eq!(block.weight, weight_operand, "reversed={reversed}");
            assert_eq!(block.other, activation_operand, "reversed={reversed}");
            assert_eq!(block.weight_codec, codecs[weight_operand]);
            assert_eq!(block.other_codec, codecs[activation_operand]);
            assert_eq!(
                bound.extents[usize::from(block.token_axes[0])],
                u64::from(TILED_ADMITTED_TOKENS)
            );
        }
    }
}

#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn programmable_tiled_cache_key_role_suffix_separates_operand_order() {
    for same_codecs in [true, false] {
        let original =
            dense_batched_score_shaped_op(TILED_ADMITTED_TOKENS, 5, TILED_ADMITTED_BATCH, 16);
        let reversed = dense_batched_score_shaped_op_with_operand_order(
            TILED_ADMITTED_TOKENS,
            5,
            TILED_ADMITTED_BATCH,
            16,
            true,
        );
        let packed_for = |bound: &BoundOp| {
            if same_codecs {
                let (first, second) = (bound.operands()[0].0, bound.operands()[1].0);
                reading_packed(
                    reading_packed(bound.clone(), first, Codec::BFloat16),
                    second,
                    Codec::BFloat16,
                )
            } else {
                bound.clone()
            }
        };
        let policy = NumericPolicy::llama_relaxed();
        let original = packed_for(&original);
        let reversed = packed_for(&reversed);
        let wide = EmitKnobs::default().with_coord_index32(false);
        let original_kernel = emit_with_knobs(&original, policy, &wide).expect("original emits");
        let reversed_kernel = emit_with_knobs(&reversed, policy, &wide).expect("reversed emits");
        let original_key = kernel_cache_key(&original, policy).expect("original identity");
        let reversed_key = kernel_cache_key(&reversed, policy).expect("reversed identity");

        let original_role = original_key.rfind("_w").expect("weight role suffix exists");
        let reversed_role = reversed_key.rfind("_w").expect("weight role suffix exists");
        assert_eq!(
            &original_key[..original_role],
            &reversed_key[..reversed_role]
        );
        assert!(original_key[original_role..].starts_with("_w0_o1"));
        assert!(reversed_key[reversed_role..].starts_with("_w1_o0"));
        assert_ne!(original_kernel.source, reversed_kernel.source);
        let codec = same_codecs.then_some(Codec::BFloat16);
        let read = |index: usize, offset: &str| operand_read(&[codec, codec], index, offset, codec);
        let weight_offset = "w_element";
        let activation_offset = "aoff + (long)lane * a_stride";
        if same_codecs {
            assert!(
                original_kernel
                    .source
                    .contains("((uint)in0[w_element * 2 + 0] << 0u)")
            );
            assert!(original_kernel.source.contains("in1[aoff * 2]"));
            assert!(
                reversed_kernel
                    .source
                    .contains("((uint)in1[w_element * 2 + 0] << 0u)")
            );
            assert!(reversed_kernel.source.contains("in0[aoff * 2]"));
            assert!(!original_kernel.source.contains("bf16_element(in"));
            assert!(!reversed_kernel.source.contains("bf16_element(in"));
        } else {
            assert!(original_kernel.source.contains(&read(0, weight_offset)));
            assert!(original_kernel.source.contains(&read(1, activation_offset)));
            assert!(reversed_kernel.source.contains(&read(1, weight_offset)));
            assert!(reversed_kernel.source.contains(&read(0, activation_offset)));
        }
    }
}

#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn programmable_tiled_float_storage_does_not_depend_on_build_gate() {
    let bound = dense_batched_score_shaped_op(TILED_ADMITTED_TOKENS, 5, TILED_ADMITTED_BATCH, 16);
    let BoundOpKind::Reduce {
        ref output_axes, ..
    } = bound.kind
    else {
        panic!("dense fixture reduces")
    };
    for codecs in [[Some(Codec::Float16), None], [None, Some(Codec::Float16)]] {
        assert!(
            dense_block_with_reason(
                &bound,
                &codecs,
                NumericPolicy::llama_relaxed(),
                output_axes,
                &EmitKnobs::default(),
            )
            .is_ok()
        );
    }
    for codecs in [[Some(Codec::BFloat16), None], [None, Some(Codec::BFloat16)]] {
        assert!(
            dense_block_with_reason(
                &bound,
                &codecs,
                NumericPolicy::llama_relaxed(),
                output_axes,
                &EmitKnobs::default(),
            )
            .is_ok()
        );
    }
    assert!(
        dense_block_with_reason(
            &bound,
            &[None, None],
            NumericPolicy::llama_relaxed(),
            output_axes,
            &EmitKnobs::default(),
        )
        .is_ok()
    );
}

/// Dense admission follows the description, not a name list: any scalar float layout with one
/// element per packed block in 8, 16 or 32 bits is admitted as a weight (FP8 here, which no list
/// ever named), and a sub-byte scalar, an integer layout and a block format are refused. The
/// admitted FP8 weight renders the wide stage with one-byte codes: 16 elements are one `uint4`.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn dense_admission_is_derived_from_the_description_and_admits_fp8() {
    let bound = dense_batched_score_shaped_op_with_operand_order(512, 256, 1, 2048, true);
    let BoundOpKind::Reduce {
        ref output_axes, ..
    } = bound.kind
    else {
        panic!("dense fixture reduces")
    };
    let admitted = |codec: Codec| {
        let packed = lowered(
            &reading_packed(bound.clone(), bound.operands()[1].0, codec),
            NumericPolicy::llama_relaxed(),
            &EmitKnobs::default(),
        );
        dense_block_with_reason(
            &packed,
            &[None, Some(codec)],
            NumericPolicy::llama_relaxed(),
            output_axes,
            &EmitKnobs::default(),
        )
        .is_ok()
    };
    for codec in [Codec::Float8E4M3Fn, Codec::Float16, Codec::BFloat16] {
        assert!(
            admitted(codec),
            "{codec:?} is a one-element whole-byte float"
        );
    }
    for codec in [Codec::Bf4E2M1, Codec::Q4K, Codec::Q8_0] {
        assert!(
            !admitted(codec),
            "{codec:?} has no one-element whole-byte float layout"
        );
    }

    let bound = reading_packed(bound.clone(), bound.operands()[1].0, Codec::Float8E4M3Fn);
    let source = emit_with_knobs(
        &bound,
        NumericPolicy::llama_relaxed(),
        &EmitKnobs::default().with_tiled_gemm_dense(true),
    )
    .expect("an fp8 weight emits the dense kernel")
    .source;
    let decode = format!(
        "omega_dense_run_{}",
        crate::identity::description_fingerprint(&FloatLayout::E4M3FN)
    );
    assert!(source.contains("device const uchar* in1"), "{source}");
    assert!(source.contains("uint4 w_vec[1];"), "{source}");
    assert!(
        source.contains(&format!(
            "w_regs[15] = {decode}(((w_vec[0][3] >> 24u) & 0xff));"
        )) || source.contains(&format!(
            "w_regs[15] = {decode}(((w_vec[0][3] >> 24u) & 0xffu));"
        )),
        "{source}"
    );
    assert!(
        source.contains(&layout_render::layout_load_msl(
            FloatLayout::E4M3FN,
            &decode
        )),
        "{source}"
    );
}

/// [`push_tiled_gemm_body`]'s empty-group guard, driven with a hand-built
/// [`TiledGemmBlock`] -- [`lowered_tiled_block`]'s own `is_empty()` gate
/// never lets a real caller build one of these, so this drives the
/// emitter's internal contract directly.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn push_tiled_gemm_body_rejects_an_empty_token_axis_group() {
    let bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
    let block = TiledGemmBlock {
        weight: 0,
        other: 1,
        reduce_dim: 1,
        token_axes: Vec::new(),
        feature_axes: vec![0],
        codec: Codec::Q4K,
        gathered: None,
        tile: TiledGemmTile::CONFIGURED,
    };
    let mut source = String::new();
    let error = push_tiled_gemm_body(
        &mut source,
        bound.node,
        &[0],
        2,
        &block,
        "float",
        &ComposedBody::leaf(ScalarOp::Identity),
        &[],
        &crate::identity::MetalOnlyExtras::default(),
    )
    .expect_err("an empty token axis group is never built by lowered_tiled_block");
    assert!(matches!(
        error,
        EmitError::EmptyAxisGroup { group: "token", .. }
    ));
}

/// [`push_tiled_gemm_body`]'s axis-lookup guard: a hand-built
/// [`TiledGemmBlock`] naming an axis outside `output_axes` --
/// [`lowered_tiled_block`] only ever builds `token_axes`/`feature_axes`
/// as a subset of `output_axes`, so this too drives the internal
/// contract directly.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn push_tiled_gemm_body_rejects_an_axis_not_in_output_axes() {
    let bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
    let block = TiledGemmBlock {
        weight: 0,
        other: 1,
        reduce_dim: 1,
        token_axes: vec![5],
        feature_axes: vec![0],
        codec: Codec::Q4K,
        gathered: None,
        tile: TiledGemmTile::CONFIGURED,
    };
    let mut source = String::new();
    let error = push_tiled_gemm_body(
        &mut source,
        bound.node,
        &[0],
        2,
        &block,
        "float",
        &ComposedBody::leaf(ScalarOp::Identity),
        &[],
        &crate::identity::MetalOnlyExtras::default(),
    )
    .expect_err("axis 5 is never in output_axes [0]");
    assert!(matches!(
        error,
        EmitError::AxisNotInOutputAxes { axis: 5, .. }
    ));
}

/// [`push_tiled_gemm_body`]'s `#[cfg(not(feature = "metal-tiled-gemm"))]`
/// stub and [`tiled_gemm_threadgroups`]'s own non-feature arm both
/// name this exact state: the tiled path reached without the feature
/// that alone can build a real `TiledGemmBlock`.
#[cfg(not(feature = "metal-tiled-gemm"))]
#[test]
fn push_tiled_gemm_body_is_disabled_without_the_metal_tiled_gemm_feature() {
    let bound = tiled_gemm_op(16, 256, 4);
    let block = TiledGemmBlock {
        token_axes: Vec::new(),
        feature_axes: Vec::new(),
        tile: TiledGemmTile::CONFIGURED,
    };
    let mut source = String::new();
    let error = push_tiled_gemm_body(
        &mut source,
        bound.node,
        &[0],
        2,
        &block,
        "float",
        &ComposedBody::leaf(ScalarOp::Identity),
        &[],
        &crate::identity::MetalOnlyExtras::default(),
    )
    .expect_err("the tiled path never exists without metal-tiled-gemm");
    assert!(matches!(error, EmitError::TiledGemmFeatureDisabled { .. }));

    let error = tiled_gemm_threadgroups(bound.node, 4, 16, TiledGemmTile::CONFIGURED)
        .expect_err("the tiled path never exists without metal-tiled-gemm");
    assert!(matches!(error, EmitError::TiledGemmFeatureDisabled { .. }));
}

#[cfg(not(feature = "metal-tiled-gemm"))]
#[test]
fn tiled_gemm_never_triggers_without_the_metal_tiled_gemm_feature() {
    // 16 tokens clears every plausible threshold; without the feature
    // compiled in, `TILED_GEMM_MIN_TOKENS` does not exist at all and
    // `lowered_tiled_block` always returns `None` — see that function's
    // own doc. This test is cfg-gated the OPPOSITE way from the
    // `metal-tiled-gemm`-only tests below: it proves the tiled path is
    // invisible in the build that does not opt into it.
    let bound = tiled_gemm_op(16, 256, 4);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4K);

    let source = emit(&bound, NumericPolicy::default())
        .expect("emits")
        .source;
    assert!(
        !source.contains("simdgroup_multiply_accumulate"),
        "the tiled GEMM path must not exist at all without `metal-tiled-gemm`:\n{source}"
    );
    assert!(
        source.contains("sumf["),
        "16 tokens must still take the row-blocked path when the feature is off:\n{source}"
    );
}

#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn decode_shape_stays_on_the_row_blocked_path_with_tiled_gemm_compiled_in() {
    // ONE token (real decode's own shape) is below
    // `TILED_GEMM_MIN_TOKENS` (8) regardless of how large the feature
    // axis is — proves decode keeps taking the vector path even when
    // the tiled kernel is compiled into the binary, the exact
    // correctness requirement ROW 107 states.
    let bound = tiled_gemm_op(1, 256, 4096);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed_lowered(bound, weight_node, Codec::Q4K);

    assert!(
        lowered_tiled_block(
            &bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &[1, 0],
            &EmitKnobs::default()
        )
        .ok()
        .is_none(),
        "one token must never clear TILED_GEMM_MIN_TOKENS"
    );
    let source = emit(&bound, NumericPolicy::default())
        .expect("emits")
        .source;
    assert!(
        !source.contains("simdgroup_multiply_accumulate"),
        "a one-token (decode-shaped) dispatch must not take the tiled GEMM path:\n{source}"
    );
    assert!(
        source.contains("sumf["),
        "a one-token dispatch must still take the row-blocked path:\n{source}"
    );
}

/// a decode-shaped (`token_total == 1`) op must never carry `_u`, and its
/// cache key/source/grid/threadgroup_width must be identical regardless of
/// `PROXIMA_MULTI_ROW_UNROLL`, since unroll changes only body text, never
/// dispatch geometry.
#[cfg(feature = "metal-core")]
#[test]
fn multi_row_unroll_decode_shape_keeps_current_key_source_grid_and_width() {
    let bound = packed_row_multi_token_op(1, 256, 256);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4_0);

    let (baseline_key, baseline_source, baseline_dispatch) =
        key_source_dispatch(&bound, &EmitKnobs::default().with_multi_row_unroll(false));

    let (shared_key, shared_source, shared_dispatch) =
        key_source_dispatch(&bound, &EmitKnobs::default().with_multi_row_unroll(true));

    assert!(
        !baseline_key.contains("_u"),
        "a decode-shaped op must never carry the _u suffix: {baseline_key}"
    );
    assert_eq!(
        baseline_key, shared_key,
        "decode-shaped cache key must be identical whether PROXIMA_MULTI_ROW_UNROLL is set"
    );
    assert_eq!(
        baseline_source, shared_source,
        "decode-shaped emitted source must be byte-identical whether the override is set"
    );
    assert_eq!(
        baseline_dispatch.1.threads, shared_dispatch.1.threads,
        "decode-shaped grid_threads must be identical whether the override is set"
    );
    assert_eq!(
        baseline_dispatch.1.threadgroup_width, shared_dispatch.1.threadgroup_width,
        "decode-shaped threadgroup_width must be identical whether the override is set"
    );
}

/// `c4-7-reduction-literal.md`: with `PROXIMA_REDUCTION_LITERAL` unset
/// (today's default posture, whether or not `metal-reduction-literal` is
/// even compiled in), [`MetalOnlyExtras::reduction_literal`] must stay
/// `None` and the cache key must carry no `_rl` token -- the unset-env
/// default folds no new token into the key, matching every other override in
/// this crate.
#[test]
fn reduction_literal_default_is_none_and_key_carries_no_rl_token() {
    let bound = matmul_op(4, 6144, 3);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4_0);

    let key = temp_env::with_var("PROXIMA_REDUCTION_LITERAL", None::<&str>, || {
        kernel_cache_key(&bound, NumericPolicy::default()).expect("matmul_op emits")
    });
    assert!(
        !key.contains("_rl"),
        "unset PROXIMA_REDUCTION_LITERAL must never bake a reduction-length literal into the \
         cache key: {key}"
    );
}

/// `c4-7-reduction-literal.md`'s negative boundary: `K=288` is not a
/// whole multiple of `Q4K_BLOCK_ELEMENTS` (256), so
/// `classify_packed_row_block` rejects it (`ExtentNotBlockMultiple`) and
/// the `packed_row_block` field is `None` -- `reduction_literal_value`'s own
/// admission short-circuits on that `None` regardless of the env override,
/// so the key must carry no `_rl` token even with `PROXIMA_REDUCTION_LITERAL=1`.
#[cfg(feature = "metal-reduction-literal")]
#[test]
fn reduction_literal_is_none_for_a_non_block_multiple_extent() {
    let bound = matmul_op(4, 288, 3);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4_0);

    let key = temp_env::with_var("PROXIMA_REDUCTION_LITERAL", Some("1"), || {
        kernel_cache_key(&bound, NumericPolicy::default()).expect("matmul_op emits")
    });
    assert!(
        !key.contains("_rl"),
        "K=288 is not a multiple of 256 -- classify_packed_row_block rejects it \
         (ExtentNotBlockMultiple), so reduction_literal must stay None even with the env A/B on: \
         {key}"
    );
}

/// `c4-7-reduction-literal.md`'s positive boundary set: `K=256`
/// (minimum admitted length) and `K=12288` each yield `Some` and a distinct
/// `_rl{K}` token -- proven directly against [`matmul_op`]'s own synthetic
/// shape rather than only through the real-checkpoint device test, so this
/// runs without a Metal device or the real gguf blob.
#[cfg(feature = "metal-reduction-literal")]
#[test]
fn reduction_literal_some_at_the_minimum_and_a_wide_boundary() {
    for k in [256u32, 12288u32] {
        let bound = matmul_op(4, k, 3);
        let weight_node = bound.operands()[0].0;
        let bound = reading_packed(bound, weight_node, Codec::Q4_0);

        let key = temp_env::with_var("PROXIMA_REDUCTION_LITERAL", Some("1"), || {
            kernel_cache_key(&bound, NumericPolicy::default()).expect("matmul_op emits")
        });
        assert!(
            key.contains(&format!("_rl{k}")),
            "K={k} is a whole multiple of 256 and packed_row_block admits it, so the key must \
             carry _rl{k}: {key}"
        );
    }
}

/// this switch's own toggle: `PROXIMA_REDUCTION_LITERAL=decode`
/// narrows admission to single-token ops. A genuinely multi-token op
/// ([`packed_row_multi_token_op`]'s own `token_axes = [0]` classification,
/// unlike [`matmul_op`]'s shape) must keep `reduction_literal` at `None` --
/// the same invariant [`reduction_literal_is_none_for_a_non_block_multiple_extent`]
/// checks for a different admission gate.
#[cfg(feature = "metal-reduction-literal")]
#[test]
fn reduction_literal_decode_mode_is_none_for_a_multi_token_op() {
    let bound = packed_row_multi_token_op(27, 6144, 256);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4_0);

    let key = temp_env::with_var("PROXIMA_REDUCTION_LITERAL", Some("decode"), || {
        kernel_cache_key(&bound, NumericPolicy::default()).expect("multi-token op emits")
    });
    assert!(
        !key.contains("_rl"),
        "PROXIMA_REDUCTION_LITERAL=decode must never bake a literal for a 27-token op: {key}"
    );
}

/// `PROXIMA_REDUCTION_LITERAL=decode`'s positive case: a single-token
/// ([`packed_row_multi_token_op`] with `tokens = 1`) op still bakes, the
/// same admission `=1` already grants it.
#[cfg(feature = "metal-reduction-literal")]
#[test]
fn reduction_literal_decode_mode_is_some_for_a_single_token_op() {
    let bound = packed_row_multi_token_op(1, 6144, 256);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4_0);

    let key = temp_env::with_var("PROXIMA_REDUCTION_LITERAL", Some("decode"), || {
        kernel_cache_key(&bound, NumericPolicy::default()).expect("single-token op emits")
    });
    assert!(
        key.contains("_rl6144"),
        "PROXIMA_REDUCTION_LITERAL=decode must bake a literal for a single-token op: {key}"
    );
}

/// [`multi_row_unroll_decode_shape_keeps_current_key_source_grid_and_width`]'s
/// multi-row counterpart: a real prefill shape (27 tokens) DOES take the
/// `_u` cache-key suffix, but its dispatch geometry is UNCHANGED (unroll
/// touches body text only, never `grid_threads`/`tiled_gemm_threadgroup_
/// width`).
#[cfg(feature = "metal-core")]
#[test]
fn multi_row_unroll_27_token_shape_gets_u_suffix_with_unchanged_geometry() {
    let bound = packed_row_multi_token_op(27, 256, 256);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4_0);

    let (_, _, baseline_dispatch) =
        key_source_dispatch(&bound, &EmitKnobs::default().with_multi_row_unroll(false));

    let (shared_key, _, shared_dispatch) =
        key_source_dispatch(&bound, &EmitKnobs::default().with_multi_row_unroll(true));

    assert!(
        shared_key.contains("_u"),
        "a 27-token op with multi_row_unroll on must carry the _u suffix: {shared_key}"
    );
    assert_eq!(
        shared_dispatch.1.threads, baseline_dispatch.1.threads,
        "unroll must not change grid_threads"
    );
    assert_eq!(
        shared_dispatch.1.threadgroup_width, baseline_dispatch.1.threadgroup_width,
        "unroll must not change threadgroup_width"
    );
}

/// [`multi_row_unroll_decode_shape_keeps_current_key_source_grid_and_width`]'s
/// index32 counterpart: checked both alone and with
/// `PROXIMA_MULTI_ROW_UNROLL` also on, since index32 composes with unroll.
#[cfg(feature = "metal-core")]
#[test]
fn multi_row_index32_decode_shape_keeps_current_key_source_grid_and_width() {
    let bound = packed_row_multi_token_op(1, 256, 256);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4_0);

    let baseline_knobs = EmitKnobs::default()
        .with_multi_row_unroll(false)
        .with_multi_row_index32(false);
    let (baseline_key, baseline_source, baseline_dispatch) =
        key_source_dispatch(&bound, &baseline_knobs);

    for (label, unroll) in [("index32 alone", false), ("unroll+index32", true)] {
        let shared_knobs = EmitKnobs::default()
            .with_multi_row_unroll(unroll)
            .with_multi_row_index32(true);
        let (shared_key, shared_source, shared_dispatch) =
            key_source_dispatch(&bound, &shared_knobs);

        assert!(
            !baseline_key.contains("_i32"),
            "[{label}] a decode-shaped op must never carry the _i32 suffix: {baseline_key}"
        );
        assert_eq!(
            baseline_key, shared_key,
            "[{label}] decode-shaped cache key must be identical whether PROXIMA_MULTI_ROW_INDEX32 is set"
        );
        assert_eq!(
            baseline_source, shared_source,
            "[{label}] decode-shaped emitted source must be byte-identical whether the override is set"
        );
        assert_eq!(
            baseline_dispatch.1.threads, shared_dispatch.1.threads,
            "[{label}] decode-shaped grid_threads must be identical whether the override is set"
        );
        assert_eq!(
            baseline_dispatch.1.threadgroup_width, shared_dispatch.1.threadgroup_width,
            "[{label}] decode-shaped threadgroup_width must be identical whether the override is set"
        );
    }
}

/// [`multi_row_index32_decode_shape_keeps_current_key_source_grid_and_width`]'s
/// multi-row counterpart: a real prefill shape (27 tokens) DOES take the
/// `_i32` cache-key suffix alone, or `_u_i32` with unroll also on, with
/// UNCHANGED dispatch geometry either way (index32 touches body text only,
/// same as unroll -- neither changes `grid_threads`/`tiled_gemm_
/// threadgroup_width`).
#[cfg(feature = "metal-core")]
#[test]
fn multi_row_index32_27_token_shape_gets_i32_suffix_with_unchanged_geometry() {
    let bound = packed_row_multi_token_op(27, 256, 256);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4_0);

    let baseline_knobs = EmitKnobs::default()
        .with_multi_row_unroll(false)
        .with_multi_row_index32(false);
    let (_, _, baseline_dispatch) = key_source_dispatch(&bound, &baseline_knobs);

    for (unroll, expected_suffix) in [(false, "_i32"), (true, "_u_i32")] {
        let shared_knobs = EmitKnobs::default()
            .with_multi_row_unroll(unroll)
            .with_multi_row_index32(true);
        let (shared_key, _, shared_dispatch) = key_source_dispatch(&bound, &shared_knobs);

        assert!(
            shared_key.contains(expected_suffix),
            "a 27-token op with multi_row_unroll={unroll} multi_row_index32 on must carry \
             the {expected_suffix} suffix: {shared_key}"
        );
        assert_eq!(
            shared_dispatch.1.threads, baseline_dispatch.1.threads,
            "index32 must not change grid_threads (multi_row_unroll={unroll})"
        );
        assert_eq!(
            shared_dispatch.1.threadgroup_width, baseline_dispatch.1.threadgroup_width,
            "index32 must not change threadgroup_width (multi_row_unroll={unroll})"
        );
    }
}

/// A shape whose packed weight's own flat element count
/// (`feature_total * reduction_total`) exceeds `u32::MAX` must NEVER be
/// admitted -- `multi_row_index32_active`'s own doc: `weight_base[q] + k`
/// ranges over exactly that space, and this admission rejects by that
/// arithmetic rather than by naming a codec or a hardcoded shape.
/// `65536 * 65792 = 4_313_157_632 > u32::MAX` (`4_294_967_295`), both
/// multiples of 256 so `classify_packed_row_block`'s own block-multiple gate
/// still admits the op structurally -- this is a rejection purely from the
/// index32 fit check, not from any other admission gate.
#[cfg(feature = "metal-core")]
#[test]
fn multi_row_index32_oversized_shape_not_admitted() {
    let bound = packed_row_multi_token_op(27, 65792, 65536);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4_0);

    let (baseline_key, baseline_source, baseline_dispatch) =
        key_source_dispatch(&bound, &EmitKnobs::default().with_multi_row_index32(false));

    let (shared_key, shared_source, shared_dispatch) =
        key_source_dispatch(&bound, &EmitKnobs::default().with_multi_row_index32(true));

    assert!(
        !shared_key.contains("_i32"),
        "an oversized shape must never carry the _i32 suffix even with the override set: {shared_key}"
    );
    assert_eq!(
        baseline_key, shared_key,
        "an oversized shape's cache key must be identical whether PROXIMA_MULTI_ROW_INDEX32 is set"
    );
    assert_eq!(
        baseline_source, shared_source,
        "an oversized shape's emitted source must be byte-identical whether the override is set"
    );
    assert_eq!(
        baseline_dispatch.1.threads, shared_dispatch.1.threads,
        "an oversized shape's grid_threads must be identical whether the override is set"
    );
    assert_eq!(
        baseline_dispatch.1.threadgroup_width, shared_dispatch.1.threadgroup_width,
        "an oversized shape's threadgroup_width must be identical whether the override is set"
    );
}

/// `PROXIMA_COORD_INDEX32=1` at the GENERIC cooperative-reduce seam
/// (`coord_index32_active`'s own doc): `matmul_op` with NEITHER operand
/// quantized takes the plain cooperative-reduce path (not packed-row, not
/// tiled-GEMM), so this exercises `push_cooperative_reduce_body`'s
/// coordinate-decomposition branch directly. Override on vs off must differ
/// in EXACTLY the coordinate-decomposition lines (`remaining`'s declared
/// type and the two `u.output_extents[N]` divisor casts) -- proved by a
/// line-level diff, not just "not equal" -- carry the `_c32` suffix alone,
/// and leave `grid_threads`/`threadgroup_width` unchanged (this experiment
/// narrows body text only).
#[cfg(feature = "metal-core")]
#[test]
fn coord_index32_generic_reduce_source_differs_only_in_coordinate_lines() {
    let bound = matmul_op(4, 65536, 5);

    // `coord_index32` defaults ON, so the "baseline" this test means -- the
    // wide, non-narrowed coordinate decomposition -- is pinned explicitly.
    let wide_knobs = EmitKnobs::default().with_coord_index32(false);
    let narrow_knobs = EmitKnobs::default().with_coord_index32(true);
    let policy = NumericPolicy::llama_relaxed();
    let baseline_key =
        kernel_cache_key_with_knobs(&bound, policy, &wide_knobs).expect("baseline cache key");
    let baseline_source = emit_with_knobs(&bound, policy, &wide_knobs)
        .expect("baseline emits")
        .source;
    let baseline_dispatch = kernel_dispatch_shape(&bound, policy, &EmitKnobs::default())
        .expect("baseline dispatch shape");

    let shared_key = kernel_cache_key_with_knobs(&bound, policy, &narrow_knobs)
        .expect("coord-index32 cache key");
    let shared_source = emit_with_knobs(&bound, policy, &narrow_knobs)
        .expect("coord-index32 emits")
        .source;
    let shared_dispatch = kernel_dispatch_shape(&bound, policy, &EmitKnobs::default())
        .expect("coord-index32 dispatch shape");

    assert!(
        shared_key.contains("_c32") && !baseline_key.contains("_c32"),
        "override must add exactly the _c32 suffix: baseline={baseline_key} shared={shared_key}"
    );
    assert_eq!(
        baseline_key.replace("_c32", ""),
        shared_key.replace("_c32", ""),
        "the only cache-key difference must be the _c32 suffix"
    );
    assert_eq!(
        baseline_dispatch.1.threads, shared_dispatch.1.threads,
        "coord_index32 must not change grid_threads"
    );
    assert_eq!(
        baseline_dispatch.1.threadgroup_width, shared_dispatch.1.threadgroup_width,
        "coord_index32 must not change threadgroup_width"
    );

    let baseline_lines: Vec<&str> = baseline_source.lines().collect();
    let shared_lines: Vec<&str> = shared_source.lines().collect();
    assert_eq!(
        baseline_lines.len(),
        shared_lines.len(),
        "override must not add or remove lines, only change coordinate-decomposition lines"
    );
    let mut differing_lines = Vec::new();
    for (index, (baseline_line, shared_line)) in
        baseline_lines.iter().zip(shared_lines.iter()).enumerate()
    {
        if baseline_line != shared_line {
            differing_lines.push((index, *baseline_line, *shared_line));
        }
    }
    assert!(
        !differing_lines.is_empty(),
        "coord_index32 must change at least one line when admitted"
    );
    for (index, baseline_line, shared_line) in &differing_lines {
        let touches_remaining =
            baseline_line.contains("remaining") && shared_line.contains("remaining");
        assert!(
            touches_remaining,
            "line {index} differs but is not a coordinate-decomposition line: \
             baseline={baseline_line:?} shared={shared_line:?}"
        );
    }
}

/// A decode/single-token-shaped op through the SAME generic cooperative-
/// reduce seam: unlike the `multi_row_*` family (which structurally
/// excludes `token_total == 1`), `coord_index32_active` has no per-token
/// concept at all -- it is admitted here (`n = 1` still gives every output
/// axis an extent in `[1, u32::MAX]`), and the narrowed vs wide decomposition
/// still produce byte-identical OUTPUT VALUES (this unit test proves the
/// narrowing is admitted and changes only the same coordinate lines; the
/// actual output-bit equality is the Metal A/B gate, not reachable from this
/// no-device unit test).
#[test]
fn coord_index32_single_token_shape_is_admitted_with_same_narrowing() {
    let bound = matmul_op(4, 4096, 1);

    let shared_key = kernel_cache_key_with_knobs(
        &bound,
        NumericPolicy::llama_relaxed(),
        &EmitKnobs::default().with_coord_index32(true),
    )
    .expect("coord-index32 cache key");

    assert!(
        shared_key.contains("_c32"),
        "a single-token op reaching the generic cooperative-reduce seam must still be admitted: {shared_key}"
    );
}

#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn many_token_matmul_takes_the_tiled_gemm_path() {
    // exactly TILED_GEMM_MIN_TOKENS tokens clears the gate; 4 weight rows is
    // deliberately NOT a multiple of TILE_DIM (8), exercising the
    // boundary-tile mask on the feature axis in the same test that
    // proves the path is taken at all.
    let bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed_lowered(bound, weight_node, Codec::Q4K);

    assert!(
        lowered_tiled_block(
            &bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &[1, 0],
            &EmitKnobs::default()
        )
        .ok()
        .is_some(),
        "TILED_GEMM_MIN_TOKENS tokens must clear TILED_GEMM_MIN_TOKENS"
    );
    let source = emit(&bound, NumericPolicy::default())
        .expect("emits")
        .source;
    assert!(
        source.contains("simdgroup_multiply_accumulate"),
        "a TILED_GEMM_MIN_TOKENS-token dispatch must take the tiled GEMM path:\n{source}"
    );
    assert!(
        source.contains("simdgroup_load"),
        "the tiled path must stage both operand tiles:\n{source}"
    );
    assert!(
        source.contains("feature_extent"),
        "the boundary mask must read the feature extent from uniforms, never bake it in:\n{source}"
    );
}

/// Real-production-shaped matmul: weight `[features, k]` (k innermost),
/// activation `[tokens, k]` (k innermost), output `[tokens, features]`
/// (FEATURE innermost) -- `lowering_census.rs`'s own `matmul_op` convention,
/// the actual einsum shape the real spec's weight matmuls take. UNLIKE
/// `tiled_gemm_op` above (whose activation and output both happen to lay
/// out the OPPOSITE axis as contiguous -- confirmed empirically),
/// this fixture is what
/// item 3c (`wide_activation_load`, needs `k` contiguous on the
/// activation) actually admits.
#[cfg(feature = "metal-tiled-gemm")]
fn real_shaped_tiled_gemm_op(
    tokens: u32,
    k: u32,
    features: u32,
) -> (BoundOp, proxima_tensor::NodeId) {
    let mut program = Vec::new();
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(tokens), Extent::Static(k)],
            name: None,
        },
    );
    let weight = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(features), Extent::Static(k)],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (activation, IndexMap::Affine(map::projection(3, &[0, 2]))),
                (weight, IndexMap::Affine(map::projection(3, &[1, 2]))),
            ],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: Some("real_shaped_tiled_gemm".into()),
        }),
    );
    let shapes = infer(&program, &[]).expect("real-shaped tiled gemm op infers");
    let bound = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("real-shaped tiled gemm op lowers")
    .into_iter()
    .next()
    .expect("one fused bound emitted");
    (bound, weight)
}

/// Dumps the wide-weight-stage kernel's emitted MSL for the real
/// `[K=1536, M=6144] x N=510` `Q4_0` shape (see `docs/model-interop/
/// discipline.md` ROW C4.12's own IR verification) to
/// `PROXIMA_STAGE_DUMP_DIR` when that env var is set --
/// a no-op assertion-only pass otherwise, so this stays a normal fast test
/// in every other run and never writes files in CI.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn wide_weight_stage_msl_dump_for_the_real_q4_0_shape() {
    let (bound, weight_node) = real_shaped_tiled_gemm_op(510, 1536, 6144);
    let bound = reading_packed(bound, weight_node, Codec::Q4_0);

    let off_source = emit_with_knobs(
        &bound,
        NumericPolicy::default(),
        &EmitKnobs::default().with_tiled_gemm_wide_weight_stage(false),
    )
    .expect("emits")
    .source;
    let on_source = emit_with_knobs(
        &bound,
        NumericPolicy::default(),
        &EmitKnobs::default().with_tiled_gemm_wide_weight_stage(true),
    )
    .expect("emits")
    .source;
    assert_ne!(
        off_source, on_source,
        "the switch must change the emitted source"
    );

    if let Ok(dir) = std::env::var("PROXIMA_STAGE_DUMP_DIR") {
        std::fs::write(format!("{dir}/q4_0_wide_off.metal"), &off_source)
            .expect("writes the off-arm MSL dump");
        std::fs::write(format!("{dir}/q4_0_wide_on.metal"), &on_source)
            .expect("writes the on-arm MSL dump");
    }
}

/// The staging-loop switches (`tiled_gemm_wide_act_load`, item 3c, and
/// `tiled_gemm_slim_tgmem`, phase 2), now default ON: explicitly off must leave
/// the emitted source and cache key byte-identical to the phase-1 (pre-switch)
/// baseline -- same posture as `switch_off_keeps_the_source_and_cache_key_on_the_
/// serial_path` (`dense_batched_tiled_gemm_parity.rs`) and every other switch in
/// this file. The default knobs must render the same marker and cache key as
/// explicit on, so this test cannot pass by the new code paths silently never
/// firing on the default path either.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn staging_switches_default_on_render_unless_explicitly_disabled() {
    let (bound, weight_node) = real_shaped_tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
    let bound = reading_packed(bound, weight_node, Codec::Q4K);
    let policy = NumericPolicy::default();

    let all_off = EmitKnobs::default()
        .with_tiled_gemm_wide_act_load(false)
        .with_tiled_gemm_slim_tgmem(false)
        .with_tiled_gemm_mm_layout(false);
    let off_source = emit_with_knobs(&bound, policy, &all_off)
        .expect("emits")
        .source;
    let off_key = kernel_cache_key_with_knobs(&bound, policy, &all_off).expect("cache key derives");
    for marker in ["act_tile_interior", "tg_shared"] {
        assert!(
            !off_source.contains(marker),
            "explicitly disabled staging switches must never emit {marker:?}:\n{off_source}"
        );
    }

    // each case holds the OTHER staging switch explicitly off while varying the
    // named one, so this isolates a single switch's own effect instead of
    // letting the other switch's default-on behavior leak into every arm.
    type Setter = fn(EmitKnobs, bool) -> EmitKnobs;
    let cases: [(&str, Setter, Setter, &str); 2] = [
        (
            "tiled_gemm_wide_act_load",
            EmitKnobs::with_tiled_gemm_wide_act_load,
            EmitKnobs::with_tiled_gemm_slim_tgmem,
            "act_tile_interior",
        ),
        (
            "tiled_gemm_slim_tgmem",
            EmitKnobs::with_tiled_gemm_slim_tgmem,
            EmitKnobs::with_tiled_gemm_wide_act_load,
            "tg_shared",
        ),
    ];
    for (name, set_named, set_other, marker) in cases {
        let isolated = set_other(EmitKnobs::default().with_tiled_gemm_mm_layout(false), false);
        let on_knobs = set_named(isolated.clone(), true);
        let on_source = emit_with_knobs(&bound, policy, &on_knobs)
            .expect("emits")
            .source;
        assert!(
            on_source.contains(marker),
            "{name}=on must actually render its new code path (missing {marker:?}):\n{on_source}"
        );
        let on_key =
            kernel_cache_key_with_knobs(&bound, policy, &on_knobs).expect("cache key derives");
        assert_ne!(
            on_key, off_key,
            "{name}=on must render under a DIFFERENT cache key than the off baseline, or the two \
             kernels would collide in the pipeline cache"
        );

        let default_named = EmitKnobs::default().with_tiled_gemm_mm_layout(false);
        let default_knobs = set_other(default_named, false);
        assert_eq!(
            default_knobs, on_knobs,
            "{name}: the default knobs must equal explicit on, which is what makes the default render the marker"
        );

        let zero_knobs = set_named(isolated, false);
        let zero_source = emit_with_knobs(&bound, policy, &zero_knobs)
            .expect("emits")
            .source;
        assert_eq!(
            zero_source, off_source,
            "{name}=off must be byte-identical to the all-off baseline"
        );
    }
}

#[cfg(feature = "metal-tiled-gemm")]
#[proxima::test]
#[case::q2k(Codec::Q2K)]
#[case::q4_1(Codec::Q4_1)]
#[case::iq4_nl(Codec::Iq4Nl)]
async fn codec_without_a_tiled_decode_description_never_takes_the_tiled_gemm_path(
    #[case] codec: Codec,
) {
    let bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, codec);

    assert_eq!(
        tiled_decode(codec),
        None,
        "{codec:?} must have no description for this test to mean anything"
    );
    assert_eq!(
        tiled_block_with_reason(
            &bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &[1, 0],
            &EmitKnobs::default()
        )
        .err(),
        Some(TiledGemmRejection::NotPackedRowBlock(
            PackedRowBlockRejection::NotKQuantCodec
        )),
        "a {codec:?} weight has no decode description and must be rejected by codec"
    );
    let source = emit(&bound, NumericPolicy::default())
        .expect("emits")
        .source;
    assert!(
        !source.contains("simdgroup_multiply_accumulate"),
        "a {codec:?} weight must not emit the tiled GEMM kernel:\n{source}"
    );
}

/// `tiled_gemm_wide_weight_stage` default ON: explicitly off emits the
/// one-thread-per-row staging loop (no `wws_`-prefixed locals at all);
/// unset or `"1"` emits the per-thread block-pointer setup and `half4`
/// vector stores this switch adds, and a `Q4_K` weight decodes through its
/// own description (`q4k_dequant_half16`) -- never `Q4_0`'s.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn wide_weight_stage_emits_wide_decode_and_vector_stores_when_switch_on() {
    let bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4K);

    let off_source = emit_with_knobs(
        &bound,
        NumericPolicy::default(),
        &EmitKnobs::default().with_tiled_gemm_wide_weight_stage(false),
    )
    .expect("emits")
    .source;
    assert!(
        !off_source.contains("wws_blk0"),
        "the explicitly disabled path must not emit the wide-weight-stage schedule:\n{off_source}"
    );

    let on_source = emit_with_knobs(
        &bound,
        NumericPolicy::bit_exact().with_input_rounding(true),
        &EmitKnobs::default().with_tiled_gemm_mm_layout(false),
    )
    .expect("emits")
    .source;
    assert!(
        on_source.contains("wws_blk0") && on_source.contains("half4("),
        "tiled_gemm_wide_weight_stage=on must emit the per-thread block pointer and half4 \
         vector stores:\n{on_source}"
    );
    assert!(
        on_source.contains("q4k_dequant_half16(wws_blk0, wws_slot0, wws_decoded)")
            && !on_source.contains("q4_0_dequant_half16"),
        "a Q4_K weight must decode through its own description, and no other codec's description \
         text may be spliced into its preamble:\n{on_source}"
    );
}

/// `Q4_0`'s own arm of the same switch -- decodes through the description's
/// `q4_0_dequant_half16` (`ushort` word loads), the same function every other
/// schedule stages it with.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn wide_weight_stage_emits_the_described_q4_0_decode_when_switch_on() {
    let bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4_0);

    let on_source = emit_with_knobs(
        &bound,
        NumericPolicy::default(),
        &EmitKnobs::default()
            .with_tiled_gemm_wide_weight_stage(true)
            .with_tiled_gemm_mm_layout(false),
    )
    .expect("emits")
    .source;
    assert!(
        on_source.contains("q4_0_dequant_half16(wws_blk0, wws_slot0, wws_decoded)"),
        "a Q4_0 weight with the switch on must decode through its description at the per-thread cursor:\n{on_source}"
    );
}

/// [`preamble`]'s own doc: a description's `msl` is spliced only into a kernel
/// that calls it. With `tiled_gemm_wide_weight_stage` at its default (
/// ON) a Q4_0 shape that admits the tiled-GEMM path renders byte-identically
/// to explicit `"1"` and stages through the per-thread cursor; explicit `"0"`
/// stages through the per-row cursor instead -- the same description either
/// way. A Q4_0 shape below `TILED_GEMM_MIN_TOKENS` takes the
/// packed-row-blocked path, where the switch does not apply: unset and
/// explicit `"0"` render identically and never carry the description's text
/// -- the shape `packed_row_blocked_s1_byte_identity.rs`'s own fixture pins,
/// and the one the unconditional-prelude splice bloated before this gate
/// existed.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn wide_weight_stage_unset_stages_tiled_q4_0_through_the_cursor_decoder_and_packed_row_q4_0_never_carries_it()
 {
    let tiled_bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
    let tiled_weight = tiled_bound.operands()[0].0;
    let tiled_bound = reading_packed(tiled_bound, tiled_weight, Codec::Q4_0);
    let render = |wide_weight_stage: Option<bool>| {
        let base = EmitKnobs::default()
            .with_tiled_gemm_q4_0(true)
            .with_tiled_gemm_mm_layout(false);
        let knobs = wide_weight_stage.map_or(base.clone(), |value| {
            base.with_tiled_gemm_wide_weight_stage(value)
        });
        emit_with_knobs(&tiled_bound, NumericPolicy::default(), &knobs)
            .expect("emits")
            .source
    };
    let unset_source = render(None);
    assert_eq!(
        unset_source,
        render(Some(true)),
        "a Q4_0 tiled-GEMM shape must render identically whether the switch is default or \
         explicitly enabled"
    );
    assert!(
        unset_source.contains("q4_0_dequant_half16(wws_blk0, wws_slot0, wws_decoded)"),
        "the default must decode Q4_0 at the per-thread cursor:\n{unset_source}"
    );
    let disabled_source = render(Some(false));
    assert!(
        !disabled_source.contains("wws_blk0")
            && disabled_source.contains("q4_0_dequant_half16(blk, slot + 0u, decoded)"),
        "the per-thread cursor must not appear while the switch is explicitly off, and the \
         per-row schedule decodes through the same description:\n{disabled_source}"
    );

    let packed_row_bound = tiled_gemm_op(1, 256, 4);
    let packed_row_weight = packed_row_bound.operands()[0].0;
    let packed_row_bound = reading_packed(packed_row_bound, packed_row_weight, Codec::Q4_0);
    let unset_source = emit_with_knobs(
        &packed_row_bound,
        NumericPolicy::default(),
        &EmitKnobs::default(),
    )
    .expect("emits")
    .source;
    let disabled_source = emit_with_knobs(
        &packed_row_bound,
        NumericPolicy::default(),
        &EmitKnobs::default().with_tiled_gemm_wide_weight_stage(false),
    )
    .expect("emits")
    .source;
    assert_eq!(
        unset_source, disabled_source,
        "a packed-row (non-tiled) Q4_0 shape must render identically whether the switch is \
         unset or explicitly disabled"
    );
    assert!(
        !unset_source.contains("q4_0_dequant_half16"),
        "a packed-row (non-tiled) Q4_0 kernel must never carry the tiled decode description's text at all:\n{unset_source}"
    );
}

/// `tiled_gemm_mm_layout` default ON: the default renders byte-identically to
/// explicit `"1"` under the same cache key, explicit `"0"` renders the
/// row-major tile under a different one, and the layout needs the wide weight
/// stage (it reuses its two-threads-per-row schedule): with that switch off the
/// row-major tile renders whatever `MM_LAYOUT` says.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn mm_layout_default_on_renders_unless_explicitly_disabled_or_the_weight_stage_is_off() {
    let (bound, weight_node) = real_shaped_tiled_gemm_op(TILED_ADMITTED_TOKENS, 1536, 128);
    let bound = reading_packed(bound, weight_node, Codec::Q4_0);
    let render = |mm_layout: Option<bool>, weight_stage: Option<bool>| {
        let with_layout = mm_layout.map_or(EmitKnobs::default(), |value| {
            EmitKnobs::default().with_tiled_gemm_mm_layout(value)
        });
        let knobs = weight_stage.map_or(with_layout.clone(), |value| {
            with_layout.with_tiled_gemm_wide_weight_stage(value)
        });
        let production = NumericPolicy::bit_exact().with_input_rounding(true);
        let source = emit_with_knobs(&bound, production, &knobs)
            .expect("emits")
            .source;
        let key =
            kernel_cache_key_with_knobs(&bound, production, &knobs).expect("cache key derives");
        (source, key)
    };

    let (unset_source, unset_key) = render(None, None);
    let (enabled_source, enabled_key) = render(Some(true), None);
    let (disabled_source, disabled_key) = render(Some(false), None);
    assert_eq!(
        unset_source, enabled_source,
        "unset must render exactly what explicit \"1\" renders"
    );
    assert_eq!(
        unset_key, enabled_key,
        "unset must share explicit \"1\"'s cache key"
    );
    assert_ne!(
        unset_key, disabled_key,
        "the two tile layouts must never share a pipeline cache entry"
    );
    assert!(
        unset_source.contains("mm_weight_store")
            && unset_source.contains("q4_0_dequant_half16(wws_blk0"),
        "the default must stage the weight in the mm layout and decode with the fused form:\n{unset_source}"
    );
    assert!(
        !disabled_source.contains("mm_weight_store")
            && disabled_source.contains("*(threadgroup half4 *)&weight_tile["),
        "an explicit \"0\" must keep the row-major tile:\n{disabled_source}"
    );

    let (without_stage, _) = render(None, Some(false));
    assert!(
        !without_stage.contains("mm_weight_store"),
        "without the wide weight stage the mm layout has no schedule to ride and must not render:\n{without_stage}"
    );
}

/// The mm layout never loads a fragment transposed (that is its point: the
/// operands are stored in the orientation the multiply reads), multiplies in
/// the `token x k` by `k x feature` order, and stores its `token x feature`
/// accumulators transposed into the `[feature][token]` tile the copy-out
/// reads; the row-major layout keeps its transposed activation load.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn mm_layout_loads_fragments_untransposed_and_stores_the_accumulators_transposed() {
    let (bound, weight_node) = real_shaped_tiled_gemm_op(TILED_ADMITTED_TOKENS, 1536, 128);
    let bound = reading_packed(bound, weight_node, Codec::Q4_0);
    let render = |mm_layout: bool| {
        emit_with_knobs(
            &bound,
            NumericPolicy::default(),
            &EmitKnobs::default().with_tiled_gemm_mm_layout(mm_layout),
        )
        .expect("emits")
        .source
    };

    let mm_layout = render(true);
    assert!(mm_layout.contains(
        "simdgroup_multiply_accumulate(acc[(i % 4) * 2 + i / 4], mb[i / 4], ma[i % 4], acc[(i % 4) * 2 + i / 4])"
    ));
    assert!(
        mm_layout
            .lines()
            .filter(|line| line.contains("simdgroup_load("))
            .all(|line| !line.contains("true")),
        "no fragment load may be transposed in the mm layout:\n{mm_layout}"
    );
    assert!(
        mm_layout
            .lines()
            .any(|line| line.contains("simdgroup_store(acc[") && line.contains("ulong2(0), true")),
        "the accumulators are token x feature and must be stored transposed:\n{mm_layout}"
    );

    let row_major = render(false);
    assert!(
        row_major
            .lines()
            .any(|line| line.contains("simdgroup_load(b_frag[j]")
                && line.contains("ulong2(0), true")),
        "the row-major layout keeps the transposed activation fragment load:\n{row_major}"
    );
}

/// A unit-stride activation reads its K offset as `k0` itself; a strided one
/// reads each element through the operand accessor at the runtime stride --
/// both when the activation's K axis is not the contiguous one
/// (`tiled_gemm_op`'s `[k, token]` operand) and when the wide activation load
/// is switched off. Both arms stay behind the same layout, and the Q4_K decode
/// keeps its header-and-run form.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn mm_layout_reads_a_unit_stride_activation_at_k0_and_a_strided_one_through_the_accessor() {
    let (unit_bound, unit_weight) = real_shaped_tiled_gemm_op(TILED_ADMITTED_TOKENS, 1536, 128);
    let unit_bound = reading_packed(unit_bound, unit_weight, Codec::Q4K);
    let strided_bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, TILED_FULL_TILE_FEATURES);
    let strided_bound = reading_packed(
        strided_bound.clone(),
        strided_bound.operands()[0].0,
        Codec::Q4K,
    );
    let render = |bound: &BoundOp, wide_activation: bool| {
        let knobs = EmitKnobs::default()
            .with_tiled_gemm_mm_layout(true)
            .with_tiled_gemm_wide_act_load(wide_activation)
            .with_coord_index32(false);
        emit_with_knobs(bound, NumericPolicy::default(), &knobs)
            .expect("emits")
            .source
    };

    let unit_stride = render(&unit_bound, true);
    assert!(
        unit_stride.contains("device const float *mm_act_ptr = in"),
        "{unit_stride}"
    );
    assert!(unit_stride.contains("mm_act_ptr += 32;"), "{unit_stride}");
    assert!(
        unit_stride.contains("q4k_dequant_half16(wws_blk0, wws_slot0, decoded)"),
        "{unit_stride}"
    );

    for (label, source) in [
        ("wide activation load off", render(&unit_bound, false)),
        (
            "activation K axis not contiguous",
            render(&strided_bound, true),
        ),
    ] {
        assert!(
            source.contains("mm_act_offset = mm_act_base + k0 * u.operand_strides["),
            "{label}:\n{source}"
        );
        assert!(
            source.contains("float act_scalar[8];"),
            "{label}:\n{source}"
        );
    }
}

/// `kernel_mul_mm`'s schedule: the weight half-block is decoded (its device reads
/// issued) before the barrier that fences the previous step's multiplies, the
/// tile is stored after it, the loop ends on the multiplies with no trailing
/// barrier, and one barrier follows the loop so the epilogue may reuse the tile.
/// The multiply's loops are fully unrolled and its loads grouped by simdgroup
/// barriers.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn mm_layout_decodes_before_the_first_barrier_and_ends_the_loop_on_the_multiplies() {
    let (bound, weight_node) = real_shaped_tiled_gemm_op(TILED_ADMITTED_TOKENS, 1536, 128);
    let bound = reading_packed(bound, weight_node, Codec::Q4_0);
    let source = emit(&bound, NumericPolicy::default())
        .expect("emits")
        .source;
    let position = |needle: &str, from: usize| {
        source[from..]
            .find(needle)
            .map(|found| from + found)
            .unwrap_or_else(|| panic!("`{needle}` not found after byte {from}:\n{source}"))
    };

    let decode = position("q4_0_dequant_half16(wws_blk0", 0);
    let first_barrier = position("threadgroup_barrier(mem_flags::mem_threadgroup);", decode);
    let store = position("weight_tile[mm_weight_store", decode);
    assert!(
        decode < first_barrier && first_barrier < store,
        "decode, barrier, store:\n{source}"
    );

    let multiply = position("simdgroup_multiply_accumulate(", store);
    let loop_end = position(
        "\n    }\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n",
        multiply,
    );
    assert!(
        !source[multiply..loop_end].contains("threadgroup_barrier("),
        "no threadgroup barrier may sit between the multiplies and the end of the loop:\n{source}"
    );
    let unrolled = source
        .matches("_Pragma(\"clang loop unroll(full)\")")
        .count();
    assert_eq!(
        unrolled, 4,
        "the multiply step has four fully unrolled loops:\n{source}"
    );
    assert_eq!(
        source
            .matches("simdgroup_barrier(mem_flags::mem_none);")
            .count(),
        3,
        "the loads are fenced from the multiplies by three simdgroup barriers:\n{source}"
    );
}

/// The kernel's `[[threadgroup(0)]]` argument and the launch's bound length are
/// decided by one predicate; this pins that they can never disagree, for each
/// switch the lever rides on and for the dense-batched path it never covers.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn dynamic_tgmem_kernel_argument_and_launch_length_always_agree() {
    let (packed, weight_node) = real_shaped_tiled_gemm_op(TILED_ADMITTED_TOKENS, 1536, 128);
    let q4_0 = reading_packed(packed.clone(), weight_node, Codec::Q4_0);
    let q4k = reading_packed(packed.clone(), weight_node, Codec::Q4K);
    let dense = dense_batched_score_shaped_op(510, 512, 8, 128);
    let render = |bound: &BoundOp, lever: bool, slim: bool, grid2d: bool| {
        let knobs = EmitKnobs::default()
            .with_tiled_gemm_dynamic_tgmem(lever)
            .with_tiled_gemm_slim_tgmem(slim)
            .with_tiled_gemm_grid2d(grid2d)
            .with_tiled_gemm_dense(true);
        let production = NumericPolicy::bit_exact().with_input_rounding(true);
        let kernel = emit_with_knobs(bound, production, &knobs).expect("emits");
        let bytes = kernel.grid.grid2d.map_or(0, |spec| spec.threadgroup_bytes);
        (kernel.source.contains("[[threadgroup(0)]]"), bytes)
    };

    for (label, formatted) in [("q4_0", &q4_0), ("q4k", &q4k)] {
        let (declared, bytes) = render(formatted, true, true, true);
        assert!(declared, "{label}: the default declares the argument");
        assert_eq!(
            bytes,
            tiled_gemm_shared_bytes(TiledGemmTile::CONFIGURED, default_weight_stage_bytes()),
            "{label}: the default binds the array's size"
        );
        assert_eq!(
            tiled_gemm_shared_bytes(TiledGemmTile::CONFIGURED, default_weight_stage_bytes()),
            8192,
            "the 64 x 32 x 32 tile is ggml's 8192 bytes"
        );

        for (reason, off) in [
            ("lever off", render(formatted, false, true, true)),
            ("slim store off", render(formatted, true, false, true)),
            ("grid launch off", render(formatted, true, true, false)),
        ] {
            assert_eq!(
                off,
                (false, 0),
                "{label}: {reason} must declare no argument and bind no length"
            );
        }
    }

    let (declared, bytes) = render(&dense, true, true, true);
    assert_eq!(
        (declared, bytes),
        (false, 0),
        "the dense-batched path keeps its declared array"
    );
}

/// The dense-batched-gemm path (`push_dense_batched_gemm_body`) has no
/// codec-decode arm at all -- both operands are plain `float` -- so this
/// switch, unlike `tiled_gemm_direct_store`, must never activate for it
/// even when both switches admit.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn wide_weight_stage_never_applies_to_the_dense_batched_gemm_path() {
    let knobs = EmitKnobs::default()
        .with_tiled_gemm_dense(true)
        .with_tiled_gemm_wide_weight_stage(true);
    let bound = dense_batched_score_shaped_op(510, 512, 8, 128);
    let codecs = bound.operand_formats().collect::<Vec<_>>();
    let BoundOpKind::Reduce {
        ref output_axes, ..
    } = bound.kind
    else {
        panic!("dense_batched_score_shaped_op always builds a Keep::Reduce fold")
    };
    assert!(
        !wide_weight_stage_active(&bound, &codecs, output_axes, &knobs),
        "the dense-batched-gemm path has no codec-decode arm; the wide-weight-stage \
         switch must never activate for it"
    );
}

/// The regression this switch's own doc warns about (`grid_threads` over-
/// dispatch, ROW 113's precedent): the kernel's OWN attribute form and the
/// dispatched grid shape must never disagree. `source.contains(..
/// threadgroup_position_in_grid..)` (the body took the 2D-attribute form) iff
/// `grid.grid2d.is_some()` (the driver dispatches `dispatchThreadgroups`) --
/// checked for BOTH the tiled (packed) body and the dense-batched body, and
/// for BOTH switch states, so a future change to either side alone (the
/// renderer's own signature swap, or `grid2d_for`'s own admission) trips this
/// test the moment the two stop agreeing.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn grid2d_kernel_attribute_form_and_dispatched_grid_always_agree() {
    let tiled_bound = tiled_gemm_op(510, 1536, 128);
    let tiled_weight = tiled_bound.operands()[0].0;
    let tiled_bound = reading_packed(tiled_bound, tiled_weight, Codec::Q4_0);

    let dense_bound = dense_batched_score_shaped_op(510, 512, 8, 128);

    for grid2d_env in [false, true] {
        let knobs = EmitKnobs::default().with_tiled_gemm_grid2d(grid2d_env);
        {
            let tiled_kernel = emit_with_knobs(&tiled_bound, NumericPolicy::default(), &knobs)
                .expect("tiled emits");
            let (_, tiled_grid) = kernel_dispatch_shape(
                &lowered(&tiled_bound, NumericPolicy::default(), &knobs),
                NumericPolicy::default(),
                &knobs,
            )
            .expect("tiled dispatch shape");
            let tiled_2d_attrs = tiled_kernel
                .source
                .contains("[[threadgroup_position_in_grid]]");
            assert_eq!(
                tiled_2d_attrs,
                tiled_grid.grid2d.is_some(),
                "tiled body: source carries 2D attributes ({tiled_2d_attrs}) must match \
                 grid.grid2d.is_some() ({:?}) at tiled_gemm_grid2d={grid2d_env:?}",
                tiled_grid.grid2d,
            );
            if let Some(grid2d) = tiled_grid.grid2d {
                assert_eq!(
                    grid2d.form,
                    Grid2DForm::TileCoordinates,
                    "the tiled-GEMM lever's launch reads tile coordinates, never the flat thread index"
                );
                assert_eq!(
                    grid2d.threadgroups_x
                        * grid2d.threadgroups_y
                        * grid2d.threads_per_threadgroup_x
                        * grid2d.threads_per_threadgroup_y,
                    tiled_grid.threads,
                    "the 2D threadgroup-count grid and the flattened thread count must describe \
                     the identical launch"
                );
            }

            let dense_kernel = emit_with_knobs(&dense_bound, NumericPolicy::default(), &knobs)
                .expect("dense emits");
            let (_, dense_grid) =
                kernel_dispatch_shape(&dense_bound, NumericPolicy::default(), &knobs)
                    .expect("dense dispatch shape");
            let dense_2d_attrs = dense_kernel
                .source
                .contains("[[threadgroup_position_in_grid]]");
            assert_eq!(
                dense_2d_attrs,
                dense_grid.grid2d.is_some(),
                "dense body: source carries 2D attributes ({dense_2d_attrs}) must match \
                 grid.grid2d.is_some() ({:?}) at tiled_gemm_grid2d={grid2d_env:?}",
                dense_grid.grid2d,
            );
        }
    }
}

/// `tiled_gemm_q4_0` default ON: a `Q4_0` weight, otherwise
/// tiled-GEMM-eligible (same shape [`many_token_matmul_takes_the_tiled_gemm_path`]
/// admits for `Q4_K`), falls back to the row-blocked path only when the
/// switch is EXPLICITLY disabled -- the emitted MSL for that fallback is
/// asserted here.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn q4_0_never_takes_the_tiled_gemm_path_with_the_switch_explicitly_off() {
    let bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
    let weight_node = bound.operands()[0].0;
    let knobs = EmitKnobs::default().with_tiled_gemm_q4_0(false);
    let bound = lowered(
        &reading_packed(bound, weight_node, Codec::Q4_0),
        NumericPolicy::default(),
        &knobs,
    );

    assert!(
        lowered_tiled_block(
            &bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &[1, 0],
            &knobs
        )
        .ok()
        .is_none(),
        "a Q4_0 weight must never take the tiled GEMM path with the switch explicitly off"
    );

    let off_source = emit_with_knobs(&bound, NumericPolicy::default(), &knobs)
        .expect("emits")
        .source;
    assert!(
        !off_source.contains("simdgroup_multiply_accumulate"),
        "a Q4_0 weight must not emit the tiled GEMM kernel with the switch explicitly off:\n{off_source}"
    );
}

/// `tiled_gemm_q4_0` at its default (on): the same `Q4_0` weight must take
/// the tiled path exactly as explicit on does, byte-identically.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn q4_0_takes_the_tiled_gemm_path_by_default() {
    let bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed_lowered(bound, weight_node, Codec::Q4_0);
    let default_knobs = EmitKnobs::default();

    assert!(
        lowered_tiled_block(
            &bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &[1, 0],
            &default_knobs
        )
        .ok()
        .is_some(),
        "a Q4_0 weight must take the tiled GEMM path with the default knobs"
    );
    let unset_source = emit_with_knobs(&bound, NumericPolicy::default(), &default_knobs)
        .expect("emits")
        .source;
    assert!(
        unset_source.contains("simdgroup_multiply_accumulate"),
        "a Q4_0 weight must emit the tiled GEMM kernel with the default knobs:\n{unset_source}"
    );
    let on_source = emit_with_knobs(
        &bound,
        NumericPolicy::default(),
        &EmitKnobs::default().with_tiled_gemm_q4_0(true),
    )
    .expect("emits")
    .source;
    assert_eq!(
        unset_source, on_source,
        "the default and explicit on must emit byte-identical MSL for a Q4_0 weight"
    );
}

/// `tiled_gemm_q4_0` on: the same `Q4_0` weight now takes the
/// `simdgroup_matrix`-tiled path, decoding through the per-element
/// `q4_0_element` accessor (already unconditional in the prelude via
/// [`crate::identity`]'s own `q4_0_unpack_msl`) rather than `Q4_K`'s
/// batched `q4k_header_for`/`q4k_run8` pair -- scheduling, packing and
/// tiling stay the SAME emitted lines either codec takes; only this decode
/// differs, matching the owner's standing rule that only the decoder may be
/// codec-specific.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn q4_0_takes_the_tiled_gemm_path_with_the_switch_on() {
    let bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed_lowered(bound, weight_node, Codec::Q4_0);

    let knobs = EmitKnobs::default()
        .with_tiled_gemm_q4_0(true)
        .with_tiled_gemm_wide_weight_stage(false);
    assert!(
        lowered_tiled_block(
            &bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &[1, 0],
            &knobs
        )
        .ok()
        .is_some(),
        "a Q4_0 weight must take the tiled GEMM path with the switch on"
    );
    let source = emit_with_knobs(&bound, NumericPolicy::default(), &knobs)
        .expect("emits")
        .source;
    assert!(
        source.contains("simdgroup_multiply_accumulate"),
        "a Q4_0 weight with the switch on must take the tiled GEMM path:\n{source}"
    );
    assert!(
        source.contains("q4_0_dequant_half16(blk, slot + 0u, decoded)"),
        "the Q4_0 tiled-GEMM arm must decode through its description's function:\n{source}"
    );
    // the prelude declares `q4k_header_for`/`q4k_run8` unconditionally
    // (every decode helper is always emitted, see `signature_tokens_
    // prelude.rs`'s own comment), so this checks the BODY invocation
    // pattern, not mere textual presence of the declaration.
    assert!(
        !source.contains("q4k_dequant_half16(blk") && !source.contains("q4k_run8(blk"),
        "a Q4_0 weight must never call the Q4_K decode helpers:\n{source}"
    );
}

/// [`TiledGemmRejection::BroadcastEpilogueNotSupported`]'s own admission
/// gate: a broadcast-reduce epilogue can never structurally reach a real
/// packed matmul (its own fold body is never a bare `weight * activation`
/// product, `is_plain_product_reduce` and `render_reduce`'s own broadcast
/// gate both exclude it), so this hand-mutates the ONE field the gate reads
/// on an otherwise-real tiled-eligible `Q4_0` op -- driving the admission
/// contract directly, the same "hand-built shape a real classifier never
/// produces" posture [`push_tiled_gemm_body_rejects_an_empty_token_axis_group`]
/// already takes for [`TiledGemmBlock`] itself. The fix under test: admission
/// declines BEFORE any renderer runs (`lowered_tiled_block`, `kernel_cache_key`
/// both return `Ok`/the expected `Err` with no `_tgq0` token folded in),
/// never an [`EmitError`] surfacing at emit time the way it did before this
/// gate existed.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn q4_0_broadcast_epilogue_declines_tiled_gemm_admission_without_erroring() {
    let bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
    let weight_node = bound.operands()[0].0;
    let mut bound = reading_packed(bound, weight_node, Codec::Q4_0);

    let BoundOpKind::Reduce {
        output_axes,
        epilogue_broadcast_axes,
        ..
    } = &mut bound.kind
    else {
        panic!("tiled_gemm_op always builds a Keep::Reduce fold")
    };
    *epilogue_broadcast_axes = output_axes.clone();

    let codecs = bound.operand_formats().collect::<Vec<_>>();
    let knobs = EmitKnobs::default().with_tiled_gemm_q4_0(true);
    let admission = tiled_block_with_reason(&bound, &codecs, &[1, 0], &knobs);
    assert!(
        matches!(
            admission,
            Err(TiledGemmRejection::BroadcastEpilogueNotSupported)
        ),
        "a broadcast-reduce epilogue must decline tiled-GEMM admission naming that gate, \
         not error later at render time"
    );
    let key = kernel_cache_key_with_knobs(&bound, NumericPolicy::default(), &knobs)
        .expect("an admission decline must fall back, never error, at cache-key time");
    assert!(
        !key.contains("_tgq0"),
        "a declined broadcast epilogue must never fold the tiled-Q4_0 token into the \
         cache key: {key}"
    );
}

/// The facts table (`staged_entry`) lists a format only when this predicate holds: the predicate
/// this test exercises directly ([`tiled_gemm_block_k_chunk_aligned`]) is
/// the exact arithmetic `push_tiled_gemm_body`'s weight-staging chunk loop
/// runs (`num_chunks = block_k.div_ceil(chunk_width)`, last chunk's write
/// extent `num_chunks * chunk_width`) -- `block_k=48, chunk_width=32` is
/// the overrun this names concretely: `num_chunks=2`, extent `64` overruns
/// the row's own 48-wide bound by 16 `half` slots into the next row's own
/// staged data (or past `weight_tile`'s end, on the tile's last row). No
/// build-time `tiled_gemm.block_k` reaches this combination today
/// (`omega/build.rs`'s `require_divides_q4k_block` + `require_multiple_
/// of_eight` jointly rule it out -- every admitted value is a power-of-two
/// divisor of 256 that is also a multiple of 8, and every such value is
/// either <= 32 or a whole multiple of 32), so this predicate is the
/// explicit backstop against a future relaxation of either rule, not a
/// path reachable through today's legal build.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn tiled_gemm_block_k_chunk_aligned_rejects_a_ragged_combination() {
    assert!(
        !tiled_gemm_block_k_chunk_aligned(48, 32),
        "block_k=48 is not <= chunk_width=32 and not a multiple of it -- \
         push_tiled_gemm_body's chunk loop would write chunks at offsets \
         0 and 32, the second one extending to 64, 16 half-slots past the \
         row's own 48-wide bound"
    );
    assert!(
        tiled_gemm_block_k_chunk_aligned(32, 32),
        "block_k == chunk_width is exactly one covering chunk"
    );
    assert!(
        tiled_gemm_block_k_chunk_aligned(16, 32),
        "block_k < chunk_width clamps to a single block_k-wide chunk"
    );
    assert!(
        tiled_gemm_block_k_chunk_aligned(64, 32),
        "block_k a whole multiple of chunk_width covers with no remainder"
    );
}

/// The classification-time counterpart to the predicate test above: proves
/// TODAY's actual build-time `crate::sized::TILED_GEMM_BLOCK_K` still
/// keeps both codecs this path admits in the facts table (`staged_entry`),
/// so the alignment gate never regresses the real, currently working
/// shapes.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn lowered_tiled_block_admits_todays_real_sized_block_k_for_both_codecs() {
    let bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
    let weight_node = bound.operands()[0].0;

    let bound = reading_packed_lowered(bound, weight_node, Codec::Q4K);
    let codecs = bound.operand_formats().collect::<Vec<_>>();
    let knobs = EmitKnobs::default().with_tiled_gemm_q4_0(true);
    let admission = lowered_tiled_block(&bound, &codecs, &[1, 0], &knobs);
    assert!(
        admission.is_ok(),
        "today's build-time TILED_GEMM_BLOCK_K must stay chunk-aligned for Q4_K"
    );

    let bound = reading_packed_lowered(bound, weight_node, Codec::Q4_0);
    let codecs = bound.operand_formats().collect::<Vec<_>>();
    let admission = lowered_tiled_block(&bound, &codecs, &[1, 0], &knobs);
    assert!(
        admission.is_ok(),
        "today's build-time TILED_GEMM_BLOCK_K must stay chunk-aligned for Q4_0"
    );
}

#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn multi_head_shaped_matmul_stays_on_the_row_blocked_path_regardless_of_token_count() {
    // 32 sequence positions clears TILED_GEMM_MIN_TOKENS handily, but
    // this op keeps TWO weight-owned output axes (`heads`, `head_dim`)
    // declared in the REVERSE of the weight's own outer-to-inner nesting
    // (`multi_head_matmul_op`'s own doc) -- `axes_fold_contiguously`
    // declines that group, so this is `lowered_tiled_block`'s documented
    // scope limit, not a silent gap. A NATURAL declared order (heads
    // before head_dim, matching the weight's own nesting) folds
    // contiguously and correctly clears tiled-GEMM admission instead --
    // this fixture exists to prove the limit still exists for the
    // shapes it should.
    let bound = multi_head_matmul_op(32, 8, 128, 4096);
    let weight_node = bound.operands()[1].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4K);

    let codecs = bound.operand_formats().collect::<Vec<_>>();
    assert!(
        packed_row_block_lowered(&bound, &EmitKnobs::default()).is_some(),
        "test fixture must actually clear the row-blocked gate for this assertion to mean anything"
    );
    let BoundOpKind::Reduce { output_axes, .. } = &bound.kind else {
        panic!("multi_head_matmul_op always builds a Keep::Reduce fold")
    };
    assert!(
        lowered_tiled_block(&bound, &codecs, output_axes, &EmitKnobs::default())
            .ok()
            .is_none(),
        "a 3-output-axis matmul must never take the 2-D tiled GEMM path"
    );
    let source = emit(&bound, NumericPolicy::default())
        .expect("emits")
        .source;
    assert!(
        !source.contains("simdgroup_multiply_accumulate"),
        "a multi-head-shaped matmul must stay on the row-blocked path:\n{source}"
    );
}

pub(super) fn cumsum_op(extent: u32) -> BoundOp {
    let mut program = Vec::new();
    let source = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(extent)],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: source,
            in_map: IndexMap::Affine(map::projection(1, &[0])),
            out_map: IndexMap::Affine(map::projection(1, &[0])),
            keep: Keep::Scan,
            name: None,
        }),
    );
    let shapes = infer(&program, &[]).expect("cumsum infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("cumsum lowers")
    .into_iter()
    .next()
    .expect("one bound emitted")
}

/// `table[ids[s], d]` over iteration space `(s, d)`: the same worked
/// example `map.rs`'s docs use, as a standalone elementwise gather.
pub(super) fn embedding_lookup_op(vocab: u32, dim: u32, seq: u32) -> BoundOp {
    let mut program = Vec::new();
    let table = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(vocab), Extent::Static(dim)],
            name: None,
        },
    );
    let ids = append(
        &mut program,
        Op::Input {
            dtype: DType::INT32,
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
            dtype: DType::FLOAT32,
            body: ScalarOp::Identity,
            operands: vec![(table, gathered_map)],
            name: None,
        },
    );
    let shapes = infer(&program, &[]).expect("embedding lookup infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("embedding lookup lowers")
    .into_iter()
    .next()
    .expect("one bound emitted")
}

#[test]
fn a_gather_op_emits_an_indices_binding_and_the_fetch_uniforms() {
    let bound = embedding_lookup_op(50_000, 8, 4);
    let kernel = emit(&bound, NumericPolicy::default()).expect("gather emits");

    assert_eq!(
        kernel.entry, "omega_elementwise_r2_n1_identity_g1",
        "the gather bit is part of the structural fingerprint"
    );
    assert_eq!(
        kernel.bindings,
        vec![
            Binding::Input(bound.operands()[0].0),
            Binding::Indices(
                bound.operands()[0]
                    .2
                    .as_ref()
                    .expect("operand 0 gathers")
                    .indices
            ),
            Binding::Output(bound.node),
            Binding::Uniforms,
            Binding::Fault,
        ],
        "inputs, then indices, then output, then uniforms, then the fault buffer"
    );
    assert!(kernel.source.contains("gather_idx0"));
    assert!(kernel.source.contains("gather_index_base"));
    assert!(kernel.source.contains("gather_element_stride"));
    assert!(kernel.source.contains("gather_extent"));
    assert_eq!(kernel.grid.threads, 4 * 8, "seq x feature, vocab absent");
}

#[test]
fn expert_source_emission_appends_payload_and_descriptor_bindings() {
    let bound = embedding_lookup_op(50_000, 8, 4);
    let kernel = emit_with_expert_sources(
        &bound,
        NumericPolicy::default(),
        &EmitKnobs::default(),
        bound.operands()[0].0,
    )
    .expect("expert-source ABI emits");

    assert_eq!(
        &kernel.bindings[kernel.bindings.len() - 2..],
        &[
            Binding::ExpertPayloads(bound.operands()[0].0),
            Binding::ExpertDescriptors(bound.operands()[0].0),
        ],
        "expert buffers follow the ordinary input/index/output/uniform ABI"
    );
    assert!(kernel.source.contains("expert_payloads"));
    assert!(kernel.source.contains("expert_descriptors"));
    assert!(kernel.source.contains("struct ExpertPayloadDescriptor"));
}

#[test]
fn preamble_contains_mixed_expert_codec_selector() {
    let source = MIXED_EXPERT_READ_MSL;
    assert!(source.contains("mixed_expert_element"));
    assert!(source.contains("selected.codec == 1u"));
    assert!(source.contains("selected.codec == 2u"));
    assert!(source.contains("selected.codec == 3u"));
    assert!(source.contains("selected.codec == 4u"));
}

/// The routed Q4_K expert reduction from `gathered_expert_product`: a
/// cooperative reduce (not row-blocked), so `push_cooperative_gather_fetch`
/// emits both the clamp line (`fetched0 = max((long)0, min(fetched0`) and
/// the broadcast line (`fetched0 = (long)simd_broadcast_first`) for the
/// same weight index -- the exact pair
/// `expert_codec_declared_once_when_both_substitution_markers_fire` below
/// checks does not double-declare `expert_codec0`.
fn routed_q4k_reduce_kernel() -> Kernel {
    let mut program = Vec::new();
    let stack = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(3), Extent::Static(256), Extent::Static(2)],
            name: Some("expert_stack".into()),
        },
    );
    let route = append(
        &mut program,
        Op::Input {
            dtype: DType::INT32,
            shape: vec![Extent::Static(4)],
            name: Some("route".into()),
        },
    );
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(4), Extent::Static(256)],
            name: Some("activation".into()),
        },
    );
    let gathered =
        proxima_tensor::spec::gathered_expert_product(&mut program, stack, route, activation);
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: gathered,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0, 2])),
            keep: Keep::Reduce,
            name: Some("routed_q4k".into()),
        }),
    );
    let shapes = infer(&program, &[]).expect("routed reduction infers");
    let bound = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("routed reduction lowers")
    .into_iter()
    .find(|bound| matches!(bound.kind, BoundOpKind::Reduce { .. }))
    .expect("reduction bound op exists");
    let bound = reading_packed(bound.clone(), bound.operands()[0].0, Codec::Q4K);
    emit_with_expert_sources(
        &bound,
        NumericPolicy::default(),
        &EmitKnobs::default(),
        bound.operands()[0].0,
    )
    .expect("routed reduction emits")
}

#[test]
fn routed_q4k_reduce_uses_cooperative_gather_fetch() {
    let kernel = routed_q4k_reduce_kernel();
    assert!(kernel.source.contains("simd_sum(accumulator)"));
    assert!(
        kernel
            .source
            .contains("simd_broadcast_first((uint)fetched0)")
    );
    assert!(kernel.source.contains("q4k_header_for"));
    assert!(
        kernel.source.contains("byte_length == 0u")
            && kernel
                .source
                .contains("0x80000000u | min((uint)fetched0 + 1u"),
        "a missing routed expert must fault before the descriptor byte offset is read"
    );
}

#[test]
fn expert_codec_declared_once_when_both_substitution_markers_fire() {
    let kernel = routed_q4k_reduce_kernel();
    assert!(
        kernel
            .source
            .contains("fetched0 = max((long)0, min(fetched0"),
        "fixture must exercise the clamp marker for this regression to mean anything:\n{}",
        kernel.source
    );
    assert!(
        kernel
            .source
            .contains("fetched0 = (long)simd_broadcast_first"),
        "fixture must exercise the broadcast marker for this regression to mean anything:\n{}",
        kernel.source
    );
    assert_eq!(
        kernel.source.matches("uint expert_codec0 = ").count(),
        1,
        "both the clamp and broadcast substitution markers fire for weight 0 in this \
         cooperative (non-row-blocked) kernel -- the codec must be declared exactly once, \
         not once per marker, or Metal rejects the source as `redefinition of 'expert_codec0'`:\n{}",
        kernel.source
    );
}

#[test]
fn a_gather_kernel_binds_and_declares_the_fault_buffer() {
    let bound = embedding_lookup_op(50_000, 8, 4);
    let kernel = emit(&bound, NumericPolicy::default()).expect("gather emits");

    assert!(
        kernel.bindings.contains(&Binding::Fault),
        "a gather kernel must bind a fault buffer"
    );
    assert!(kernel.source.contains("device atomic_uint* fault"));
    assert!(
        kernel
            .source
            .contains("atomic_fetch_max_explicit(&fault[0]")
    );
    assert!(
        kernel
            .source
            .contains("fetched0 < 0 || fetched0 >= ((int)u.gather_extent[0])"),
        "the fault check must run before the clamp, on the unclamped fetched value"
    );
}

#[test]
fn a_gather_free_op_names_and_binds_exactly_as_before_gather_existed() {
    let bound = elementwise_tanh_op(10);
    let kernel = emit(&bound, NumericPolicy::default()).expect("gather-free elementwise emits");
    assert!(
        !kernel.entry.contains("_g"),
        "a gather-free kernel's name must not grow a gather suffix"
    );
    assert!(!kernel.source.contains("gather_idx"));
    assert!(
        !kernel.source.contains("fault") && !kernel.source.contains("atomic_uint"),
        "a gather-free kernel must not gain any fault-reporting machinery"
    );
    assert_eq!(
        kernel.bindings,
        vec![
            Binding::Input(bound.operands()[0].0),
            Binding::Output(bound.node),
            Binding::Uniforms,
        ],
        "gather-free bindings are unchanged: input, output, uniforms — no fault buffer"
    );
}

#[test]
fn elementwise_op_emits_one_input_one_output_and_a_matching_grid() {
    let bound = elementwise_tanh_op(10);
    let kernel = emit(&bound, NumericPolicy::default()).expect("elementwise emits");

    assert_eq!(kernel.entry, "omega_elementwise_r1_n1_tanh");
    assert_eq!(
        kernel.bindings,
        vec![
            Binding::Input(bound.operands()[0].0),
            Binding::Output(bound.node),
            Binding::Uniforms
        ]
    );
    assert!(
        kernel
            .source
            .contains("kernel void omega_elementwise_r1_n1_tanh")
    );
    assert!(
        kernel
            .source
            .contains("tanh(clamp(scratch[0], -20.0f, 20.0f))")
    );
    assert_eq!(kernel.grid.threads, 10);
}

/// A plain, unfused `Reduce` (identity element body, `Add`/`Zero`) over a
/// 3D input, keeping exactly `output_rank_axes` of its 3 iteration axes
/// and folding the rest — the minimal-pair generator ROW 93's
/// `kernel_cache_key` regression test needs: two calls with the SAME
/// `rank` (3) and operand count (1) but a DIFFERENT `output_rank_axes.len()`
/// share every field `entry_name` recorded before this row (rank, operand
/// count, body, reduce op, keep, init) while `render_reduce` still sizes
/// `output_extents`/`reduction_extents` differently for each — proving
/// `output_axes.len()` had to join the key, not just decorate a doc-comment.
fn rank3_identity_sum_op(output_rank_axes: &[u16]) -> BoundOp {
    let mut program = Vec::new();
    let source = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(2), Extent::Static(2), Extent::Static(2)],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: source,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, output_rank_axes)),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    let shapes = infer(&program, &[]).expect("rank3 identity sum infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("rank3 identity sum lowers")
    .into_iter()
    .next()
    .expect("one bound emitted")
}

#[test]
fn distinct_output_rank_at_same_total_rank_yields_distinct_cache_keys_and_source() {
    let keeps_two_axes = rank3_identity_sum_op(&[0, 1]);
    let keeps_one_axis = rank3_identity_sum_op(&[0]);

    assert_eq!(
        keeps_two_axes.extents.len(),
        keeps_one_axis.extents.len(),
        "same total rank"
    );
    assert_eq!(
        keeps_two_axes.operands().len(),
        keeps_one_axis.operands().len(),
        "same operand count"
    );

    let key_two_axes =
        kernel_cache_key(&keeps_two_axes, NumericPolicy::default()).expect("cache key builds");
    let key_one_axis =
        kernel_cache_key(&keeps_one_axis, NumericPolicy::default()).expect("cache key builds");
    assert_ne!(
        key_two_axes, key_one_axis,
        "a coarser key would let a 1-output-axis fold hit the 2-output-axis pipeline"
    );

    let source_two_axes = emit(&keeps_two_axes, NumericPolicy::default())
        .expect("emits")
        .source;
    let source_one_axis = emit(&keeps_one_axis, NumericPolicy::default())
        .expect("emits")
        .source;
    assert_ne!(
        source_two_axes, source_one_axis,
        "output_extents/reduction_extents array sizes must differ in the rendered source"
    );
}

/// The test the class defect this module fixes needed: sweep every
/// render option one axis at a time from a shared base op, and for each
/// assert BOTH the emitted source changes AND `kernel_cache_key`'s
/// identity changes with it. ROW 290 (a forgotten cooperative-reduce
/// width) and main 7312713 (wgsl/cuda forgetting the reduce epilogue)
/// are exactly the shape this would have caught: a renderer whose body
/// text moved on some axis while its own identity function stayed
/// silent about it.
#[test]
fn every_axis_that_changes_emitted_source_also_changes_kernel_cache_key() {
    // reduce op.
    let add = matmul_op_with_reduce(4, 8, 5, ScalarOp::Add);
    let max = matmul_op_with_reduce(4, 8, 5, ScalarOp::Maximum);
    assert_ne!(
        emit(&add, NumericPolicy::default()).expect("emits").source,
        emit(&max, NumericPolicy::default()).expect("emits").source,
        "reduce op must change the emitted body"
    );
    assert_ne!(
        kernel_cache_key(&add, NumericPolicy::default()).expect("cache key builds"),
        kernel_cache_key(&max, NumericPolicy::default()).expect("cache key builds"),
        "reduce op must change the identity"
    );

    // dtype (half vs wide).
    let mut program = Vec::new();
    let f32_source = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(4)],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Tanh,
            operands: vec![(f32_source, IndexMap::Affine(map::projection(1, &[0])))],
            name: None,
        },
    );
    let mut f16_program = Vec::new();
    let f16_source = append(
        &mut f16_program,
        Op::Input {
            dtype: DType::FLOAT16,
            shape: vec![Extent::Static(4)],
            name: None,
        },
    );
    append(
        &mut f16_program,
        Op::Elementwise {
            dtype: DType::FLOAT16,
            body: ScalarOp::Tanh,
            operands: vec![(f16_source, IndexMap::Affine(map::projection(1, &[0])))],
            name: None,
        },
    );
    let f32_shapes = infer(&program, &[]).expect("f32 infers");
    let f32_bound = bind(
        &program,
        &f32_shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("f32 lowers")
    .into_iter()
    .next()
    .expect("one bound emitted");
    let f16_shapes = infer(&f16_program, &[]).expect("f16 infers");
    let f16_bound = bind(
        &f16_program,
        &f16_shapes,
        &[terminal(&f16_program)],
        NumericPolicy::default(),
    )
    .expect("f16 lowers")
    .into_iter()
    .next()
    .expect("one bound emitted");
    assert_ne!(
        emit(&f32_bound, NumericPolicy::default())
            .expect("emits")
            .source,
        emit(&f16_bound, NumericPolicy::default())
            .expect("emits")
            .source,
        "dtype must change the emitted body (half vs. float declarations)"
    );
    assert_ne!(
        kernel_cache_key(&f32_bound, NumericPolicy::default()).expect("cache key builds"),
        kernel_cache_key(&f16_bound, NumericPolicy::default()).expect("cache key builds"),
        "dtype must change the identity"
    );

    // packed codec (the census's own finding for wgsl/cuda -- confirmed
    // here it was ALREADY correct for Metal).
    let bound = matmul_op(4, 256, 5);
    let weight_node = bound.operands()[0].0;
    let bound_q4k = reading_packed(bound.clone(), weight_node, Codec::Q4K);
    let bound_q5k = reading_packed(bound, weight_node, Codec::Q5K);
    assert_ne!(
        emit(&bound_q4k, NumericPolicy::default())
            .expect("emits")
            .source,
        emit(&bound_q5k, NumericPolicy::default())
            .expect("emits")
            .source,
        "packed codec must change the emitted body"
    );
    assert_ne!(
        kernel_cache_key(&bound_q4k, NumericPolicy::default()).expect("cache key builds"),
        kernel_cache_key(&bound_q5k, NumericPolicy::default()).expect("cache key builds"),
        "packed codec must change the identity"
    );

    let bound = bound_q5k;

    // numeric policy -- folded into `kernel_cache_key` directly now
    // (never embedded in `emit`'s own source text, so no source-side
    // assertion here). A permission not reflected in `MathMode` (e.g.
    // `contraction` alone) must still change the identity, or two
    // kernels compiling the SAME `MathMode` under different
    // `NumericPolicy`s could share one PIPELINE_CACHE entry.
    assert_ne!(
        kernel_cache_key(&bound, NumericPolicy::bit_exact()).expect("cache key builds"),
        kernel_cache_key(&bound, NumericPolicy::bit_exact().with_contraction(true))
            .expect("cache key builds"),
        "numeric policy must change the identity, or a bit_exact- and a \
         contraction-only-compiled kernel could share one PIPELINE_CACHE \
         entry even though both compile MathMode::Safe or MathMode::Relaxed"
    );
    assert_ne!(
        kernel_cache_key(&bound, NumericPolicy::bit_exact()).expect("cache key builds"),
        kernel_cache_key(&bound, NumericPolicy::llama_relaxed()).expect("cache key builds"),
        "numeric policy must change the identity, or a bit_exact- and a \
         llama_relaxed-compiled kernel could share one PIPELINE_CACHE entry"
    );
    assert_ne!(
        kernel_cache_key(&bound, NumericPolicy::llama_relaxed()).expect("cache key builds"),
        kernel_cache_key(&bound, NumericPolicy::fast()).expect("cache key builds"),
        "numeric policy must change the identity, or a llama_relaxed- and a \
         fast-compiled kernel could share one PIPELINE_CACHE entry"
    );

    // cooperative-reduce width -- ROW 290's own defect, at the same two
    // reduce lengths that test proved COOPERATIVE_REDUCE_MIN_LEN against.
    #[cfg(feature = "metal")]
    {
        let narrow = single_axis_sum_op(34);
        let wide = single_axis_sum_op(4096);
        assert_ne!(
            kernel_cache_key(&narrow, NumericPolicy::default()).expect("cache key builds"),
            kernel_cache_key(&wide, NumericPolicy::default()).expect("cache key builds"),
            "two cooperative reduces at different widths must never share a pipeline \
             (ROW 290: a stale narrower kernel silently drops reduction terms)"
        );
    }
}

/// The regression this row's first cut of `kernel_cache_key` actually
/// shipped with (caught by `omega::metal_parity
/// attention_block_spec_parity_matches_within_epsilon` and
/// `omega::backend_parity the_wrapper_agrees_with_itself_across_cpu_and_metal`
/// going from PASS to FAIL against a real, unrelated forward): two folds
/// can share `rank` AND `output_axes.len()` (so the SAME "how many axes
/// this key" check the prior test guards would still pass both) while
/// keeping a DIFFERENT axis SET or the same set in a DIFFERENT ORDER --
/// `render_reduce`/`push_cooperative_reduce_body` bake the literal `dim`
/// tied to each `u.output_extents[index]` slot straight into the source,
/// so either change alone must also change the key.
#[test]
fn distinct_output_axis_set_at_the_same_output_rank_yields_distinct_cache_keys_and_source() {
    let keeps_first_and_second = rank3_identity_sum_op(&[0, 1]);
    let keeps_first_and_third = rank3_identity_sum_op(&[0, 2]);

    assert_eq!(
        keeps_first_and_second.extents.len(),
        keeps_first_and_third.extents.len(),
        "same total rank"
    );
    let key_first_second = kernel_cache_key(&keeps_first_and_second, NumericPolicy::default())
        .expect("cache key builds");
    let key_first_third = kernel_cache_key(&keeps_first_and_third, NumericPolicy::default())
        .expect("cache key builds");
    assert_ne!(
        key_first_second, key_first_third,
        "output_axes.len() alone cannot tell {{0,1}} from {{0,2}}"
    );

    let source_first_second = emit(&keeps_first_and_second, NumericPolicy::default())
        .expect("emits")
        .source;
    let source_first_third = emit(&keeps_first_and_third, NumericPolicy::default())
        .expect("emits")
        .source;
    assert_ne!(
        source_first_second, source_first_third,
        "the reduce dim, and every operand_strides[..][dim] read, must differ"
    );
}

#[test]
fn output_axis_order_at_the_same_axis_set_yields_distinct_cache_keys_and_source() {
    let ascending = rank3_identity_sum_op(&[0, 1]);
    let descending = rank3_identity_sum_op(&[1, 0]);

    let key_ascending =
        kernel_cache_key(&ascending, NumericPolicy::default()).expect("cache key builds");
    let key_descending =
        kernel_cache_key(&descending, NumericPolicy::default()).expect("cache key builds");
    assert_ne!(
        key_ascending, key_descending,
        "the SEQUENCE order of output_axes selects which u.output_extents slot each dim reads"
    );

    let source_ascending = emit(&ascending, NumericPolicy::default())
        .expect("emits")
        .source;
    let source_descending = emit(&descending, NumericPolicy::default())
        .expect("emits")
        .source;
    assert_ne!(
        source_ascending, source_descending,
        "reversing output_axes must reverse which dim each output_extents index feeds"
    );
}

#[test]
fn distinct_packed_codec_on_the_same_shape_yields_distinct_cache_keys_and_source() {
    let bound = matmul_op(4, 256, 5);
    let weight_node = bound.operands()[0].0;

    let bound_q4k = reading_packed(bound.clone(), weight_node, Codec::Q4K);
    let bound_q6k = reading_packed(bound, weight_node, Codec::Q6K);

    let key_q4k = kernel_cache_key(&bound_q4k, NumericPolicy::default()).expect("cache key builds");
    let key_q6k = kernel_cache_key(&bound_q6k, NumericPolicy::default()).expect("cache key builds");
    assert_ne!(
        key_q4k, key_q6k,
        "entry_name alone cannot see which codec an operand reads through"
    );

    let source_q4k = emit(&bound_q4k, NumericPolicy::default())
        .expect("emits")
        .source;
    let source_q6k = emit(&bound_q6k, NumericPolicy::default())
        .expect("emits")
        .source;
    assert_ne!(
        source_q4k, source_q6k,
        "Q4_K and Q6_K unpack through different MSL functions"
    );
}

#[test]
fn distinct_dtype_on_the_same_shape_yields_distinct_cache_keys_and_source() {
    let mut program = Vec::new();
    let source = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(4)],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Tanh,
            operands: vec![(source, IndexMap::Affine(map::projection(1, &[0])))],
            name: None,
        },
    );
    let shapes = infer(&program, &[]).expect("f32 elementwise infers");
    let f32_bound = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("f32 elementwise lowers")
    .into_iter()
    .next()
    .expect("one bound emitted");

    let mut half_program = Vec::new();
    let half_source = append(
        &mut half_program,
        Op::Input {
            dtype: DType::FLOAT16,
            shape: vec![Extent::Static(4)],
            name: None,
        },
    );
    append(
        &mut half_program,
        Op::Elementwise {
            dtype: DType::FLOAT16,
            body: ScalarOp::Tanh,
            operands: vec![(half_source, IndexMap::Affine(map::projection(1, &[0])))],
            name: None,
        },
    );
    let half_shapes = infer(&half_program, &[]).expect("f16 elementwise infers");
    let f16_bound = bind(
        &half_program,
        &half_shapes,
        &[terminal(&half_program)],
        NumericPolicy::default(),
    )
    .expect("f16 elementwise lowers")
    .into_iter()
    .next()
    .expect("one bound emitted");

    let key_f32 = kernel_cache_key(&f32_bound, NumericPolicy::default()).expect("cache key builds");
    let key_f16 = kernel_cache_key(&f16_bound, NumericPolicy::default()).expect("cache key builds");
    assert_ne!(
        key_f32, key_f16,
        "entry_name does not encode dtype on its own"
    );

    let source_f32 = emit(&f32_bound, NumericPolicy::default())
        .expect("emits")
        .source;
    let source_f16 = emit(&f16_bound, NumericPolicy::default())
        .expect("emits")
        .source;
    assert_ne!(
        source_f32, source_f16,
        "float vs half declarations must differ in source"
    );
}

#[test]
fn same_structure_different_extents_share_one_cache_key() {
    let small = elementwise_tanh_op(4);
    let large = elementwise_tanh_op(4096);

    assert_eq!(
        kernel_cache_key(&small, NumericPolicy::default()).expect("cache key builds"),
        kernel_cache_key(&large, NumericPolicy::default()).expect("cache key builds"),
        "a cache keyed on structure must still hit across concrete extents"
    );
}

#[test]
fn fused_matmul_op_emits_two_inputs_a_reduction_loop_and_a_row_by_col_grid() {
    let bound = matmul_op(4, 3, 5);
    assert!(
        matches!(bound.kind, BoundOpKind::Reduce { .. }),
        "the elementwise op must have fused into the reduce"
    );
    let kernel = emit(&bound, NumericPolicy::default()).expect("matmul emits");

    assert_eq!(kernel.entry, "omega_reduce_r3_o2_n2_multiply_add_zero");
    assert_eq!(kernel.bindings.len(), 4, "two inputs, one output, uniforms");
    assert!(matches!(kernel.bindings[2], Binding::Output(_)));
    assert!(matches!(kernel.bindings[3], Binding::Uniforms));
    assert!(
        kernel
            .source
            .contains("kernel void omega_reduce_r3_o2_n2_multiply_add_zero")
    );
    assert!(kernel.source.contains("reduction_total"));
    assert!(kernel.source.contains("(scratch[0] * scratch[1])"));
    assert!(kernel.source.contains("(accumulator + value)"));
    // `NumericPolicy::default()` is `bit_exact()` -- "bit-parity with
    // `cpu::evaluate`" (`NumericPolicy::bit_exact`'s own doc). `simd_sum`
    // is the cross-lane TREE reduction (`BoundOp::reduce_folds_as_tree`'s
    // own doc): a real reordering of this Add-fold versus the
    // left-to-right serial accumulate `cpu::evaluate` performs, so it
    // needs `NumericRewrite::TreeReduce`'s `reassociation` permission,
    // which `bit_exact` withholds by construction -- this plain
    // (unpacked, ungathered, non-broadcast-epilogue) matmul reduce now
    // takes `push_serial_reduce_body`'s one-thread-per-output loop
    // instead, matching every other bit-exact-policy reduce.
    assert!(
        !kernel.source.contains("simd_sum(accumulator)"),
        "bit-exact policy must not take the reassociating SIMD-group path"
    );
    assert!(
        kernel
            .source
            .contains("if ((long)gid >= u.output_total) { return; }"),
        "bit-exact policy must take the serial one-thread-per-output path"
    );
    assert_eq!(
        kernel.grid.threads,
        4 * 5,
        "one thread per (row, col) on the serial, bit-exact-policy path"
    );
    assert_eq!(
        kernel.grid.threadgroup_width,
        Some(32),
        "the driver dispatch width default is unaffected by the reduce's own cooperative/serial choice"
    );
}

/// A single 1-D input folded fully to a scalar via `Add` — the plain
/// shape the reduce length gate in `lower` reasons about, without
/// `matmul_op`'s fused elementwise-multiply step muddying which reduce
/// length is under test.
pub(crate) fn single_axis_sum_op(reduce_len: u32) -> BoundOp {
    let mut program = Vec::new();
    let source = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(reduce_len)],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: source,
            in_map: IndexMap::Affine(map::projection(1, &[0])),
            out_map: IndexMap::Affine(map::projection(1, &[])),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    let shapes = infer(&program, &[]).expect("single-axis sum infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("single-axis sum lowers")
    .into_iter()
    .next()
    .expect("one bound emitted")
}

pub(crate) fn rowwise_sum_op(outputs: u32, reduce_len: u32) -> BoundOp {
    sum_op_keeping(outputs, reduce_len, &[0])
}

/// A sum over both axes of an `[rows, cols]` input: one output, two reduced axes.
pub(crate) fn plane_sum_op(rows: u32, cols: u32) -> BoundOp {
    sum_op_keeping(rows, cols, &[])
}

fn sum_op_keeping(outputs: u32, reduce_len: u32, kept: &[u16]) -> BoundOp {
    let mut program = Vec::new();
    let source = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(outputs), Extent::Static(reduce_len)],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: source,
            in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
            out_map: IndexMap::Affine(map::projection(2, kept)),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    let shapes = infer(&program, &[]).expect("row-wise sum infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("row-wise sum lowers")
    .into_iter()
    .next()
    .expect("one bound emitted")
}

/// Proves the short-fold rule reads output count and length together, at the
/// `omega-runtime.toml` defaults (`serial_below_len` 32, `serial_min_outputs`
/// 65536, `min_len` 2): the 8-long combine fold is serial with a million
/// outputs (prefill) and cooperative with a thousand (decode); a 64-long fold
/// stays cooperative at any output count.
#[proxima::test]
#[case::prefill_combine_1m_outputs_len_8(1_024_000, 8, false)]
#[case::decode_combine_1k_outputs_len_8(1024, 8, true)]
#[case::one_below_output_threshold(65_535, 8, true)]
#[case::at_output_threshold(65_536, 8, false)]
#[case::long_fold_stays_cooperative_at_1m_outputs(1_024_000, 64, true)]
#[case::at_length_threshold_stays_cooperative(1_024_000, 32, true)]
async fn short_folds_route_on_output_count_and_length_together(
    #[case] outputs: u32,
    #[case] reduce_len: u32,
    #[case] expected_cooperative: bool,
) {
    let bound = rowwise_sum_op(outputs, reduce_len);

    assert_eq!(
        bound.reduce_admits_tree, expected_cooperative,
        "outputs={outputs} reduce_len={reduce_len}"
    );

    let kernel = emit(&bound, NumericPolicy::llama_relaxed()).expect("row-wise sum emits");
    assert_eq!(
        kernel.source.contains("simd_sum(accumulator)"),
        expected_cooperative,
        "emitted kernel source must agree with the route"
    );
}

/// Proven against the COMPILED `COOPERATIVE_REDUCE_MIN_LEN` constant,
/// not a hardcoded 128 — this same test body is the re-prove artifact for
/// BOTH claims the short-reduce initiative makes: at the
/// `omega-runtime.toml` default (2) it covers the unit-axis boundary
/// (1/2) while the 34 `attended`, 64 `score_even`/`score_odd`, and 4096
/// `sum_squares` shapes stay cooperative; re-run under
/// `OMEGA_COOPERATIVE_REDUCE_MIN_LEN=0`
/// (a distinct build — the constant is compile-time) it proves 0
/// restores every-qualifying-reduce-stays-cooperative, the routing every
/// build before this key existed used, because `>= 0` is vacuously true
/// for every case including the 34-length one.
#[proxima::test]
#[case::unit_axis(1)]
#[case::at_threshold_2(2)]
#[case::attended_34(34)]
#[case::score_even_odd_64(64)]
#[case::sum_squares_4096(4096)]
async fn reduce_routes_on_reduced_axis_length_against_min_len(#[case] reduce_len: u32) {
    let bound = single_axis_sum_op(reduce_len);
    let min_fold_len = executes()
        .reduce
        .expect("metal facts carry reduce limits")
        .min_fold_len;
    let structurally_cooperative = u64::from(reduce_len) >= min_fold_len;

    assert_eq!(
        bound.reduce_admits_tree,
        structurally_cooperative,
        "reduce_len={reduce_len} vs COOPERATIVE_REDUCE_MIN_LEN={}",
        crate::sized::COOPERATIVE_REDUCE_MIN_LEN
    );

    for (policy, expected_cooperative) in [
        (NumericPolicy::default(), false),
        (NumericPolicy::llama_relaxed(), structurally_cooperative),
    ] {
        let kernel = emit(&bound, policy).expect("single-axis sum emits");
        assert_eq!(
            lowered(&bound, policy, &EmitKnobs::default()).reduce_folds_as_tree,
            expected_cooperative,
            "policy gate must agree with the structural route"
        );
        assert_eq!(
            kernel.source.contains("simd_sum(accumulator)"),
            expected_cooperative,
            "emitted kernel source must agree with the policy-aware route"
        );
    }
}

#[test]
fn cached_attention_emits_one_online_softmax_dispatch() {
    let bound = cached_attention_op();
    let kernel = emit(&bound, NumericPolicy::default()).expect("cached attention emits");

    let BoundOpKind::CachedAttention {
        cached_key_rows,
        new_key_rows,
        query_groups,
        head_dim,
        ..
    } = &bound.kind
    else {
        panic!("cached_attention_op must build a CachedAttention bound op");
    };
    let context_chunks = context_chunks_for(
        *cached_key_rows + *new_key_rows,
        *query_groups,
        *head_dim,
        NumericPolicy::default(),
    );

    assert!(kernel.source.contains("long relative ="));
    assert!(kernel.source.contains("simd_sum(partial_score)"));
    assert!(kernel.source.contains("vector_index = (long)gid / 32L"));
    assert!(kernel.source.contains("weighted[local_dimension] / sum"));
    assert_eq!(kernel.bindings.len(), 10, "eight inputs, output, uniforms");
    assert_eq!(kernel.grid.threads, 32 * context_chunks);
    assert_eq!(
        kernel.grid.threadgroup_width,
        Some(query_groups * context_chunks * SIMD_WIDTH),
        "query_groups=1 -- one threadgroup per (query_row, kv_head), width \
         widened by context_chunks under `[attention_context_chunks]`"
    );
    assert!(
        !kernel.source.contains("threadgroup float shared_k_even"),
        "K/V rows are read straight from device memory into registers, \
         never staged through threadgroup memory"
    );
    assert_eq!(
        kernel.source.contains("threadgroup float shared_m["),
        context_chunks > 1,
        "the cross-simdgroup merge only exists when context splits across \
         more than one simdgroup"
    );
    assert_eq!(
        kernel
            .source
            .contains("threadgroup_barrier(mem_flags::mem_threadgroup)"),
        context_chunks > 1,
        "a threadgroup_barrier only exists for the cross-simdgroup merge, \
         never inside the per-key loop"
    );
}

/// A one-chunk dispatch must render EXACTLY the pre-context-parallel
/// body: no `context_chunks`/`chunk`/merge tokens anywhere in the
/// source, and -- since the key loop no longer stages K/V through
/// `threadgroup` memory -- no `threadgroup_barrier` token anywhere
/// either, because chunks==1 has nothing left to synchronize on. This is
/// the byte-identity guarantee `render_cached_attention`'s
/// `context_chunks <= 1` branch reuses the original string construction
/// for, verified here rather than by a stored fixture (none pre-existed
/// to snapshot against). Skipped (not failed) under a sizing override
/// aggressive enough that even this tiny fixture's context splits --
/// `cached_attention_emits_one_online_softmax_dispatch` already checks
/// grid shape agrees with `context_chunks_for` at ANY sizing, this test
/// only adds the byte-identity claim for the sizing where chunks==1.
#[test]
fn cached_attention_at_one_chunk_never_emits_context_chunk_machinery() {
    let bound = cached_attention_op();
    let BoundOpKind::CachedAttention {
        cached_key_rows,
        new_key_rows,
        query_groups,
        head_dim,
        ..
    } = &bound.kind
    else {
        panic!("cached_attention_op must build a CachedAttention bound op");
    };
    if context_chunks_for(
        *cached_key_rows + *new_key_rows,
        *query_groups,
        *head_dim,
        NumericPolicy::default(),
    ) != 1
    {
        return;
    }

    let kernel = emit(&bound, NumericPolicy::default()).expect("cached attention emits");
    assert!(!kernel.source.contains("context_chunks"));
    assert!(!kernel.source.contains("long chunk ="));
    assert!(!kernel.source.contains("shared_m["));
    assert!(!kernel.source.contains("threadgroup_barrier"));
}

#[test]
fn cumsum_op_emits_a_scan_kernel_with_one_thread_per_line() {
    let bound = cumsum_op(8);
    let kernel = emit(&bound, NumericPolicy::default()).expect("cumsum emits");

    assert_eq!(kernel.entry, "omega_scan_r1_o1_n1_identity_add_zero");
    assert!(kernel.source.contains("inner_len"));
    assert!(kernel.source.contains("out_running"));
    assert_eq!(
        kernel.grid.threads, 1,
        "no leading dims: a single scan line"
    );
}

#[test]
fn a_scan_kernel_restarts_its_accumulator_inside_the_outer_line_loop() {
    let bound = cumsum_op(8);
    let source = emit(&bound, NumericPolicy::default())
        .expect("cumsum emits")
        .source;

    let outer_loop = source.find("outer = 0").expect("the outer line loop");
    let accumulator = source
        .find("accumulator")
        .expect("the accumulator declaration");
    let seeded = source.find("seeded").expect("the seeded declaration");
    assert!(
        outer_loop < accumulator && outer_loop < seeded,
        "accumulator and seeded must be declared per outer line:\n{source}"
    );
    assert!(
        source
            .find("step = 0")
            .is_some_and(|inner| accumulator < inner),
        "the declaration must precede the inner step loop it seeds:\n{source}"
    );
}

#[test]
fn a_gathered_scan_fetches_each_step_through_the_shared_gather_form() {
    let mut bound = cumsum_op(8);
    let index_layout = Layout {
        base: 0,
        strides: [1].into_iter().collect(),
    };
    if let BoundOpKind::Reduce { operands, .. } = &mut bound.kind {
        operands[0].2 = Some(Lookup {
            indices: NodeId(0),
            index_layout,
            element_stride: 1,
            extent: 8,
        });
    }

    let kernel = emit(&bound, NumericPolicy::default()).expect("a gathered scan emits");

    assert!(kernel.source.contains("full_coord[0] = step;"));
    assert!(
        kernel
            .source
            .contains("long fetched0 = (long)gather_idx0[gather_off0];")
    );
    assert!(kernel.source.contains("scratch[0] = in0[read_off0];"));
}

#[test]
fn emit_is_deterministic_byte_equal() {
    let bound = matmul_op(4, 3, 5);
    let first = emit(&bound, NumericPolicy::default()).expect("first emit succeeds");
    let second = emit(&bound, NumericPolicy::default()).expect("second emit succeeds");
    assert_eq!(first, second);
}

#[test]
fn same_structure_different_extents_yield_identical_source_but_different_grid() {
    let small = elementwise_tanh_op(4);
    let large = elementwise_tanh_op(4096);

    let small_kernel = emit(&small, NumericPolicy::default()).expect("small emits");
    let large_kernel = emit(&large, NumericPolicy::default()).expect("large emits");

    assert_eq!(small_kernel.source, large_kernel.source);
    assert_eq!(small_kernel.entry, large_kernel.entry);
    assert_ne!(small_kernel.grid.threads, large_kernel.grid.threads);
}

#[test]
fn an_arity_mismatched_op_is_rejected() {
    let mut bound = elementwise_tanh_op(4);
    if let BoundOpKind::Elementwise { body, .. } = &mut bound.kind {
        body.steps[0].op = ScalarOp::Add; // arity 2, but the step still carries 1 arg
    }

    let error = emit(&bound, NumericPolicy::default()).expect_err("mismatched arity is rejected");
    assert!(matches!(error, EmitError::ArityMismatch { .. }), "{error}");
}

#[test]
fn a_select_reduction_body_is_rejected() {
    let mut bound = matmul_op(4, 3, 5);
    if let BoundOpKind::Reduce { reduce_op, .. } = &mut bound.kind {
        *reduce_op = ScalarOp::Select;
    }

    let error =
        emit(&bound, NumericPolicy::default()).expect_err("select reduction body is rejected");
    assert!(
        matches!(error, EmitError::ReductionBodyIsSelect { .. }),
        "{error}"
    );
}

#[test]
fn a_keep_scan_over_zero_axes_is_rejected() {
    let mut bound = cumsum_op(8);
    bound.extents.clear();
    if let BoundOpKind::Reduce { output_axes, .. } = &mut bound.kind {
        output_axes.clear();
    }

    let error = emit(&bound, NumericPolicy::default()).expect_err("an empty scan is rejected");
    assert!(matches!(error, EmitError::EmptyScan { .. }), "{error}");
}

#[test]
fn render_reduce_rejects_an_elementwise_bound_op() {
    let bound = elementwise_tanh_op(8);
    let error = render_reduce(
        &bound,
        "entry",
        &[None],
        NumericPolicy::default(),
        &EmitKnobs::default(),
        false,
        &MetalOnlyExtras::default(),
    )
    .expect_err("an elementwise chain is not a Reduce fold");
    assert!(matches!(
        error,
        EmitError::RenderKindMismatch {
            expected: "keep::reduce fold",
            found: "elementwise",
            ..
        }
    ));
}

/// `bind::BoundOpKind::Reduce::epilogue_broadcast_axes`'s own doc: a
/// non-empty value is the RMSNorm-shaped "broadcast-reduce" epilogue
/// (`x * inv_rms`, re-broadcasting the fold's scalar back over the
/// reduced axis) — no Metal kernel here widens `push_reduce_epilogue_
/// write`'s own `output_rank`-only uniform declaration to match, so this
/// must reject with a typed error rather than emit a kernel that reads
/// or writes the wrong element count. The Metal HALF of this fusion is
/// the next slice; this proves main stays correct if the bind-time half
/// lands first.
#[test]
fn render_reduce_rejects_a_broadcast_reduce_epilogue() {
    let mut bound = matmul_op(4, 8, 4);
    let BoundOpKind::Reduce {
        epilogue_broadcast_axes,
        ..
    } = &mut bound.kind
    else {
        panic!("matmul_op always builds a Keep::Reduce fold")
    };
    epilogue_broadcast_axes.push(1);

    let error = render_reduce(
        &bound,
        "entry",
        &[None],
        NumericPolicy::default(),
        &EmitKnobs::default(),
        false,
        &MetalOnlyExtras::default(),
    )
    .expect_err("a broadcast-reduce epilogue has no Metal renderer yet");
    assert!(
        matches!(error, EmitError::EpilogueNotSupported { .. }),
        "{error}"
    );
}

#[test]
fn render_scan_rejects_an_elementwise_bound_op() {
    let bound = elementwise_tanh_op(8);
    let element_type = type_token(bound.node, bound.dtype)
        .expect("the elementwise op's dtype has a Metal spelling");
    let error = render::scan(&Msl, &bound, "entry", &[None], &[], element_type)
        .expect_err("an elementwise chain is not a Reduce fold");
    assert_eq!(error, render::Refusal::NotAReduce);
}

#[test]
fn render_cached_attention_rejects_an_elementwise_bound_op() {
    let bound = elementwise_tanh_op(8);
    let error = render_cached_attention(&bound, "entry", NumericPolicy::default(), None)
        .expect_err("an elementwise chain is not a CachedAttention op");
    assert!(matches!(
        error,
        EmitError::RenderKindMismatch {
            expected: "cached_attention",
            found: "elementwise",
            ..
        }
    ));
}

#[test]
fn simd_combine_fn_rejects_a_non_cooperative_reduce_op() {
    let bound = matmul_op_with_reduce(4, 8, 3, ScalarOp::Subtract);
    let error = simd_combine_fn(bound.node, ScalarOp::Subtract)
        .expect_err("subtract is not associative-commutative");
    assert!(matches!(
        error,
        EmitError::NonCooperativeReduceOp { op: "subtract", .. }
    ));
}

#[test]
fn the_metal_dialect_spells_the_lane_combine_of_a_cooperative_op_and_declines_the_rest() {
    let spelled = Msl
        .lane_combine(ScalarOp::Maximum, "accumulator", 32, "scalar_t", "    ")
        .expect("maximum is a cooperative op");
    assert_eq!(spelled, "    scalar_t reduced = simd_max(accumulator);\n");
    assert_eq!(
        Msl.lane_combine(ScalarOp::Subtract, "accumulator", 32, "scalar_t", "    "),
        None
    );
}

#[test]
fn cooperative_identity_rejects_a_non_cooperative_reduce_op() {
    let bound = matmul_op_with_reduce(4, 8, 3, ScalarOp::Subtract);
    let error = cooperative_identity(&bound, ScalarOp::Subtract)
        .expect_err("subtract has no cooperative SIMD-group identity");
    assert!(matches!(
        error,
        EmitError::NonCooperativeReduceOp { op: "subtract", .. }
    ));
}

#[test]
fn the_lane_identity_is_the_fold_init_of_the_ops_identity_in_every_accumulator_row() {
    let mut checked = 0;
    for row in HardwareScalar::all(&Msl) {
        let accumulator = DType::Layout(row.layout());
        for op in [
            ScalarOp::Add,
            ScalarOp::Multiply,
            ScalarOp::Maximum,
            ScalarOp::Minimum,
        ] {
            let init = render::identity_init(op).expect("a cooperative op has an identity");
            assert_eq!(
                Msl.lane_identity(op, accumulator),
                Msl.fold_init(init, accumulator),
                "{op:?} {row:?}"
            );
            checked += 1;
        }
        assert_eq!(Msl.lane_identity(ScalarOp::Subtract, accumulator), None);
    }
    assert!(
        checked > 0,
        "the dialect spells at least one accumulator row"
    );
}

#[test]
fn the_cooperative_identities_of_the_bound_accumulator_keep_their_text() {
    let bound = matmul_op_with_reduce(4, 8, 3, ScalarOp::Add);
    for (op, text) in [
        (ScalarOp::Add, "0.0f"),
        (ScalarOp::Multiply, "1.0f"),
        (ScalarOp::Maximum, "-INFINITY"),
        (ScalarOp::Minimum, "INFINITY"),
    ] {
        assert_eq!(cooperative_identity(&bound, op).as_deref(), Ok(text));
    }
}

/// [`push_packed_row_blocked_body`]'s per-codec match, reached with a
/// hand-built [`PackedRowBlock`] naming a codec that is neither a K-quant
/// nor `Q8_0`/`Q4_0` -- [`classify_packed_row_block`]'s own `NotKQuantCodec`
/// gate never builds one of these in practice, so this drives the emitter's
/// internal contract directly rather than through [`emit`]. `Float16` is the
/// still-rejected exemplar (`Q5_0`/`Q5_1` now take the plane packed-row body): `Q8_0` and `Q4_0` each gained a row-blocked arm
/// (see `codec_row_block_step_bytes`/`block_super_element_msl`'s own docs) and are proved to SUCCEED through
/// this same function by
/// [`push_packed_row_blocked_body_emits_a_q8_0_row_blocked_kernel`]/
/// [`push_packed_row_blocked_body_emits_a_q4_0_row_blocked_kernel`] below,
/// not rejected here anymore.
#[test]
fn push_packed_row_blocked_body_rejects_a_non_k_quant_codec() {
    let mut bound = matmul_op(4, 256, 3);
    bound.packed_row_simdgroup_rows = Some(
        u32::try_from(default_packed_rows(&Codec::Float16).expect("metal states a base row count"))
            .expect("packed rows fit u32"),
    );
    bound.packed_row_k_split = None;
    bound.packed_row_body = Some(PackedRowBody::GenericLaneSpread);
    let block = PackedRowBlock {
        weight: 0,
        other: 1,
        reduce_dim: 1,
        codec: Codec::Float16,
        token_axes: Vec::new(),
        feature_axes: vec![0, 1],
    };
    let mut source = String::new();
    let error = push_packed_row_blocked_body(
        &mut source,
        &bound,
        ScalarOp::Add,
        ReduceInit::Zero,
        &[0, 1],
        2,
        &[Some(Codec::Float16), None],
        "float",
        &block,
        &ComposedBody::leaf(ScalarOp::Identity),
        &[],
        &EmitKnobs::default(),
        true,
        &MetalOnlyExtras::default(),
    )
    .expect_err("F16 from an expert source has no row-blocked body: the scalar run body excludes expert sources");
    assert!(
        matches!(
            error,
            EmitError::NonKQuantCodec {
                codec: "float16",
                ..
            }
        ),
        "{error:?}"
    );
}

/// [`classify_packed_row_block`] now admits [`Codec::Q8_0`]
/// (`emit_and_classify.rs`'s whitelist match) and
/// [`push_packed_row_blocked_body`] renders a real kernel body for it
/// instead of `EmitError::NonKQuantCodec` -- the gate-level half of the
/// proof; `q8_0_real_checkpoint_parity.rs`'s device test is the
/// execution-level half (real `Q8_0` checkpoint bytes, Metal fast path vs
/// dequantized-f32 CPU oracle, relative error ~2e-6).
#[test]
fn push_packed_row_blocked_body_emits_a_q8_0_row_blocked_kernel() {
    let mut bound = matmul_op(4, 256, 3);
    bound.packed_row_simdgroup_rows = Some(
        u32::try_from(default_packed_rows(&Codec::Q8_0).expect("metal states a base row count"))
            .expect("packed rows fit u32"),
    );
    bound.packed_row_k_split = None;
    bound.packed_row_body = Some(PackedRowBody::FlatByteRun);
    let block = PackedRowBlock {
        weight: 0,
        other: 1,
        reduce_dim: 1,
        codec: Codec::Q8_0,
        token_axes: Vec::new(),
        feature_axes: vec![0, 1],
    };
    let mut source = String::new();
    push_packed_row_blocked_body(
        &mut source,
        &bound,
        ScalarOp::Add,
        ReduceInit::Zero,
        &[0, 1],
        2,
        &[Some(Codec::Q8_0), None],
        "float",
        &block,
        &ComposedBody::leaf(ScalarOp::Identity),
        &[],
        &EmitKnobs::default(),
        false,
        &MetalOnlyExtras::default(),
    )
    .expect("Q8_0 now reaches the row-blocked path and renders a kernel body");
    let expected = "flat_block_levels[j]";
    assert!(
        source.contains(expected),
        "row-blocked Q8_0 body for a plain-product reduce must contain {expected}: {source}"
    );
}

/// [`classify_packed_row_block`] now admits [`Codec::Q4_0`] the same way it
/// admits [`Codec::Q8_0`] (`emit_and_classify.rs`'s whitelist match) and
/// [`push_packed_row_blocked_body`] renders a real kernel body for it
/// instead of `EmitError::NonKQuantCodec` -- the gate-level half of the
/// proof; the greedy-decode token-parity run against the pre-change
/// baseline (`Q4_0` falling to the generic cooperative reduce) is the
/// execution-level half.
#[test]
fn push_packed_row_blocked_body_emits_a_q4_0_row_blocked_kernel() {
    let mut bound = matmul_op(4, 256, 3);
    bound.packed_row_simdgroup_rows = Some(
        u32::try_from(default_packed_rows(&Codec::Q4_0).expect("metal states a base row count"))
            .expect("packed rows fit u32"),
    );
    bound.packed_row_k_split = None;
    bound.packed_row_body = Some(if q4_0_native_body_selected() {
        PackedRowBody::Reference(PackedRowReference::FlatPair)
    } else {
        PackedRowBody::GenericLaneSpread
    });
    let block = PackedRowBlock {
        weight: 0,
        other: 1,
        reduce_dim: 1,
        codec: Codec::Q4_0,
        token_axes: Vec::new(),
        feature_axes: vec![0, 1],
    };
    let mut source = String::new();
    push_packed_row_blocked_body(
        &mut source,
        &bound,
        ScalarOp::Add,
        ReduceInit::Zero,
        &[0, 1],
        2,
        &[Some(Codec::Q4_0), None],
        "float",
        &block,
        &ComposedBody::leaf(ScalarOp::Identity),
        &[],
        &EmitKnobs::default(),
        false,
        &MetalOnlyExtras::default(),
    )
    .expect("Q4_0 now reaches the row-blocked path and renders a kernel body");
    // See the sibling assertion in `q4_0_codec_takes_the_row_blocked_path_
    // at_a_256_extent` for why this branches on the native body being selected.
    if q4_0_native_body_selected() {
        assert!(
            source.contains("sumy * -8.0f"),
            "metal-q4_0-native must render ggml's inline nibble dot: {source}"
        );
    } else {
        assert!(
            source.contains("q4_0_pair_dot(blk"),
            "row-blocked Q4_0 body for a plain-product reduce must call the batched pair-dot accessor: {source}"
        );
        assert!(
            !source.contains("sumy * -8.0f"),
            "the native inline dot must not render when another body owns the geometry: {source}"
        );
    }
    assert_split_k_combine_rendered(&source);
}

/// Reachability proof for [`packed_row_nsg_factor`] (found dead: the
/// `#[cfg(feature = "metal-packed-row-nsg2")]` arm in
/// `tiled_gemm_threadgroup_width` sat AFTER an unconditional
/// `packed_row_block` return in the `Keep::Reduce` `if let` above it, so
/// it could never run for any op that reaches this function -- every
/// `packed_row_block` match IS a `Keep::Reduce` op by construction, see
/// `PackedRowBlock`'s own classification). With `metal-packed-row-nsg2`
/// on (so `split == 1`), the packed
/// row-blocked matmul's threadgroup width must be exactly double the
/// one-simdgroup default.
#[cfg(feature = "metal-packed-row-nsg2")]
#[test]
fn packed_row_nsg2_doubles_the_threadgroup_width_for_a_packed_row_blocked_matmul() {
    let bound = matmul_op(4, 256, 5);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4K);
    let quantized = bound.operand_formats().collect::<Vec<_>>();

    assert!(
        packed_row_block_lowered(&bound, &EmitKnobs::default()).is_some(),
        "test fixture must actually take the row-blocked path for this assertion to mean anything"
    );

    let width = tiled_gemm_threadgroup_width(
        &bound,
        &quantized,
        NumericPolicy::default(),
        &EmitKnobs::default(),
    )
    .expect("threadgroup width resolves for a lowered op")
    .expect("a packed row-blocked reduce always has a threadgroup width");
    assert_eq!(
        width,
        SIMD_WIDTH * 2,
        "metal-packed-row-nsg2 must double the one-simdgroup default width to 2 \
         simdgroups (PACKED_ROW_NSG); got {width}"
    );
}

/// [`packed_row_nsg2_doubles_the_threadgroup_width_for_a_packed_row_blocked_matmul`]'s
/// own twin for the rendered K-quant matvec: it is launched at ggml's own
/// nsg=2 through the same [`packed_row_nsg_factor`], so it must double the
/// threadgroup width the identical way `metal-packed-row-nsg2` does -- one
/// factor, not two competing nsg constants.
#[cfg(feature = "metal")]
#[test]
fn ggml_port_doubles_the_threadgroup_width_for_a_packed_row_blocked_matmul() {
    let bound = matmul_op(4, 256, 5);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4K);
    let quantized = bound.operand_formats().collect::<Vec<_>>();

    assert!(
        packed_row_block_lowered(&bound, &EmitKnobs::default()).is_some(),
        "test fixture must actually take the row-blocked path for this assertion to mean anything"
    );

    let width = tiled_gemm_threadgroup_width(
        &bound,
        &quantized,
        NumericPolicy::default(),
        &EmitKnobs::default(),
    )
    .expect("threadgroup width resolves for a lowered op")
    .expect("a packed row-blocked reduce always has a threadgroup width");
    assert_eq!(
        width,
        SIMD_WIDTH * 2,
        "the rendered K-quant matvec must double the one-simdgroup default width to 2 \
         simdgroups (PACKED_ROW_NSG); got {width}"
    );
}

/// [`packed_row_nsg2_doubles_the_threadgroup_width_for_a_packed_row_blocked_matmul`]'s
/// feature-off twin: without EITHER nsg2 feature compiled in, the NSG
/// factor itself must stay at one simdgroup -- proves the nsg2 fix is
/// additive, not a change to the default dispatch geometry. The expected
/// width is derived from the SAME
/// [`packed_row_dispatch`]/[`packed_row_nsg_factor`] production reads
/// rather than a literal, since a K split widens the same threadgroup.
#[cfg(not(feature = "metal-packed-row-nsg2"))]
#[test]
fn packed_row_nsg2_off_leaves_the_threadgroup_width_unchanged() {
    let bound = matmul_op(4, 256, 5);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q4K);
    let bound = lowered(&bound, NumericPolicy::default(), &EmitKnobs::default());
    let quantized = bound.operand_formats().collect::<Vec<_>>();

    let block = packed_row_block_lowered(&bound, &EmitKnobs::default()).expect(
        "test fixture must actually take the row-blocked path for this assertion to mean anything",
    );

    let (_base, split) =
        packed_row_dispatch(&bound, &block).expect("a lowered packed-row op records its rows");
    let expected_width = SIMD_WIDTH * split * packed_row_nsg_factor();

    let width = tiled_gemm_threadgroup_width(
        &bound,
        &quantized,
        NumericPolicy::default(),
        &EmitKnobs::default(),
    )
    .expect("threadgroup width resolves for a lowered op")
    .expect("a packed row-blocked reduce always has a threadgroup width");
    assert_eq!(
        width, expected_width,
        "without either nsg2 feature the packed row-blocked path's width must match \
         production's own SIMD_WIDTH * split * packed_row_nsg_factor() derivation; got {width}"
    );
}

#[test]
fn a_whole_block_lane_default_geometry_is_unsplit_and_leaves_its_kernel_key_without_a_split_suffix()
{
    let cases = [(Codec::Q8_0, 2048, 64), (Codec::Q4K, 2048, 64)];

    for (codec, reduction, rows) in cases {
        let bound = matmul_op(1, reduction, rows);
        let weight_node = bound.operands()[0].0;
        let bound = reading_packed(bound, weight_node, codec);
        let bound = lowered(&bound, NumericPolicy::default(), &EmitKnobs::default());
        packed_row_block_lowered(&bound, &EmitKnobs::default())
            .expect("fixture takes the row-blocked path");

        let key = kernel_cache_key(&bound, NumericPolicy::default()).expect("key");

        assert_eq!(
            bound.packed_row_simdgroup_rows,
            Some(
                u32::try_from(default_packed_rows(&codec).expect("metal states a base row count"))
                    .expect("packed rows fit u32")
            ),
            "{codec:?}"
        );
        assert_eq!(bound.packed_row_k_split, None, "{codec:?}");
        assert!(!key.contains("_ks"), "{codec:?}: {key}");
        assert!(!key.contains("_pr"), "{codec:?}: {key}");
    }
}

fn lane_run_fixture() -> BoundOp {
    let bound = matmul_op(1, 2048, 64);
    reading_packed(bound.clone(), bound.operands()[0].0, Codec::Q8_0)
}

#[test]
fn a_lane_run_is_selected_only_when_the_policy_admits_both_rewrites() {
    let fixture = lane_run_fixture();
    let knobs = EmitKnobs::default().with_packed_lane_run_bytes(8);
    let block = packed_row_block_lowered(&fixture, &knobs)
        .expect("fixture takes the row-blocked path");
    let expected = LaneRun {
        run_bytes: 8,
        lanes_per_block: 4,
        elements: 8,
        lane_stride: 8,
    };

    let relaxed = NumericPolicy::llama_relaxed();
    let granted = lowered(&fixture, relaxed, &knobs);
    assert_eq!(
        flat_lane_run(&granted, &block),
        Some(expected),
        "llama_relaxed"
    );
    let refused = lowered(&fixture, NumericPolicy::default(), &knobs);
    assert_eq!(
        flat_lane_run(&refused, &block),
        None,
        "bit_exact grants neither rewrite"
    );
    let off = EmitKnobs::default().with_packed_lane_run_bytes(0);
    let unset = lowered(&fixture, relaxed, &off);
    assert_eq!(
        flat_lane_run(&unset, &block),
        None,
        "run_bytes 0 is off"
    );
}

#[test]
fn the_packed_lane_run_knob_alone_selects_the_run_with_no_env() {
    let fixture = lane_run_fixture();
    let relaxed = NumericPolicy::llama_relaxed();
    let off = EmitKnobs::default().with_packed_lane_run_bytes(0);
    let on = EmitKnobs::default().with_packed_lane_run_bytes(8);
    let block = packed_row_block_lowered(&fixture, &on)
        .expect("fixture takes the row-blocked path");

    let (off_run, on_run) =
        temp_env::with_var("PROXIMA_PACKED_LANE_RUN_BYTES", None::<&str>, || {
            (
                flat_lane_run(&lowered(&fixture, relaxed, &off), &block),
                flat_lane_run(&lowered(&fixture, relaxed, &on), &block),
            )
        });

    assert_eq!(off_run, None, "knob 0, no env: the lane-per-block map");
    assert_eq!(
        on_run.map(|run| run.run_bytes),
        Some(8),
        "the knob alone selects the 8-byte run"
    );
}

fn level_stage_words_of_single_row_body(codec: Codec) -> Option<usize> {
    let bound = matmul_op_with_reduce(4, 2048, 1, ScalarOp::Add);
    let bound = reading_packed(bound.clone(), bound.operands()[0].0, codec);
    let knobs = EmitKnobs::default();
    let lowered_op = lowered(&bound, NumericPolicy::default(), &knobs);
    let quantized = lowered_op.operand_formats().collect::<Vec<_>>();

    packed_row_level_stage_words(&lowered_op, &quantized, &knobs)
}

/// By hand, one simdgroup: IQ3_S's grid is 512 u32 = 2048 B = 512 words; each of 32 threads
/// copies ceil(512 / 32) = 16; a lane reads 4 rows * 8 covered = 32 >= 16; 2048 <= 32768.
#[cfg(feature = "metal")]
#[test]
fn iq3_s_row_blocked_geometry_stages_its_512_word_grid() {
    assert_eq!(level_stage_words_of_single_row_body(Codec::Iq3S), Some(512));
}

/// By hand: IQ4_XS's ladder is 16 i8 = 16 B = 4 words; each thread copies ceil(4 / 32) = 1;
/// a lane's reads are at least 1 (4 rows * covered >= 1); 16 <= 32768.
#[cfg(feature = "metal")]
#[test]
fn iq4_xs_row_blocked_geometry_stages_its_four_word_ladder() {
    assert_eq!(level_stage_words_of_single_row_body(Codec::Iq4Xs), Some(4));
}

/// The staged word count is a literal in the kernel text, so the pipeline key carries it: IQ3_S
/// folds `_lst512`, IQ4_XS `_lst4`, and a body that stages nothing folds no `_lst`.
#[cfg(feature = "metal")]
#[test]
fn a_staged_kernel_key_names_its_word_count_and_an_unstaged_key_does_not() {
    let cases = [
        (Codec::Iq3S, Some("_lst512")),
        (Codec::Iq4Xs, Some("_lst4")),
        (Codec::Q8_0, None),
    ];

    for (codec, token) in cases {
        let bound = matmul_op_with_reduce(4, 2048, 1, ScalarOp::Add);
        let bound = reading_packed(bound.clone(), bound.operands()[0].0, codec);
        let key = kernel_cache_key(&bound, NumericPolicy::default()).expect("key");

        match token {
            Some(token) => assert!(key.contains(token), "{codec:?}: {key}"),
            None => assert!(!key.contains("_lst"), "{codec:?}: {key}"),
        }
    }
}

/// A splice that widens `gid` to `uint3` must widen the stage's thread attributes with it, since
/// Metal rejects scalar and vector thread-position attributes in one signature; the stage copy
/// keeps reading the flattened scalars.
#[test]
fn widening_the_stage_parameters_declares_vector_attributes_and_flattens_them_in_the_body() {
    let mut source = String::from(
        "kernel void entry(\n    uint3 merge_gid [[thread_position_in_grid]],\n    uint stage_tid [[thread_position_in_threadgroup]],\n    uint stage_threads [[threads_per_threadgroup]])\n{\n    uint gid = merge_gid.x;\n",
    );

    widen_stage_parameters(&mut source);

    assert!(
        source.contains("uint3 stage_tid3 [[thread_position_in_threadgroup]]"),
        "{source}"
    );
    assert!(
        source.contains("uint3 stage_threads3 [[threads_per_threadgroup]]"),
        "{source}"
    );
    assert!(!source.contains("uint stage_tid [["), "{source}");
    assert!(source.contains(")\n{\n    uint stage_tid = stage_tid3.x + stage_threads3.x * (stage_tid3.y + stage_threads3.y * stage_tid3.z);\n    uint stage_threads = stage_threads3.x * stage_threads3.y * stage_threads3.z;\n    uint gid"), "{source}");
}

#[test]
fn widening_a_source_without_stage_parameters_leaves_it_untouched() {
    let original = "kernel void entry(\n    uint3 merge_gid [[thread_position_in_grid]])\n{\n";
    let mut source = String::from(original);

    widen_stage_parameters(&mut source);

    assert_eq!(source, original);
}

/// A body that reads no level table (Q8_0, Q4_K) and a linear ladder (0 B, nothing to stage)
/// both stay in place.
#[test]
fn bodies_without_a_lane_divergent_table_stay_in_place() {
    for codec in [Codec::Q8_0, Codec::Q4K] {
        assert_eq!(
            level_stage_words_of_single_row_body(codec),
            None,
            "{codec:?}"
        );
    }
    let Codec::Levels(ternary) = Codec::Tq20 else {
        panic!("Tq20 is a level format");
    };
    assert_eq!(ternary.levels.table_bytes(), 0);
}

/// `omega-runtime.toml`'s `[attention_context_chunks]` ships
/// `keys_per_chunk = 16`, so a real 64-key merged context
/// (`cached_key_rows + new_key_rows`) is exactly the shape
/// `context_chunks_for` splits across simdgroups today -- the algebra
/// design's own worked example (`op.rs:107`'s `is_associative` has no
/// caller that gates this reassociation; this is the gate).
#[test]
fn context_chunk_merge_is_gated_by_numeric_policy_for_a_real_64_key_context() {
    let context_length: u64 = 64;
    let query_groups: u64 = 1;
    let head_dim: u64 = 4;
    assert_eq!(
        context_chunks_for(
            context_length,
            query_groups,
            head_dim,
            NumericPolicy::bit_exact()
        ),
        1,
        "bit_exact() withholds reassociation, ContextChunkMerge, so this falls back to the \
         single-pass chunk<=1 kernel `render_cached_attention` already renders"
    );
    let chunks = context_chunks_for(
        context_length,
        query_groups,
        head_dim,
        NumericPolicy::llama_relaxed(),
    );
    assert!(
        chunks > 1,
        "llama_relaxed() grants reassociation, clearing NumericRewrite::ContextChunkMerge, \
         so a 64-key context (4x omega-runtime.toml's 16-key chunk) must split across more \
         than one simdgroup; got {chunks}"
    );
}

/// ROW 388: `effective_context_chunk_cap` must return the compiled
/// `ATTENTION_CONTEXT_CHUNK_CAP` unchanged for openchat's real shape
/// (`kv_heads` 4, `group` 4 -> `query_groups=4`, `head_dim=128`) --
/// `4 * 4 * (128 + 2) = 2080` bytes per chunk, comfortably under the
/// 32768-byte threadgroup ceiling even at the compiled maximum.
#[test]
fn effective_context_chunk_cap_holds_the_compiled_cap_for_the_openchat_shape() {
    assert_eq!(
        effective_context_chunk_cap(4, 128),
        crate::sized::ATTENTION_CONTEXT_CHUNK_CAP,
        "openchat's per-chunk threadgroup footprint is well under budget"
    );
}

/// ROW 388's own defect: qwen35's `query_groups=8`/`head_dim=256` shape
/// declares `8 * 4 * (256 + 2) = 33024` bytes at the compiled cap (4),
/// past Metal's 32768-byte `threadgroup` ceiling
/// (`CACHED_ATTENTION_THREADGROUP_MEMORY_BYTES`) -- this must clamp down
/// to 3, the largest chunk count whose declared footprint (24768 bytes)
/// still fits.
#[test]
fn effective_context_chunk_cap_clamps_below_the_threadgroup_budget_for_qwen35_shape() {
    assert_eq!(
        effective_context_chunk_cap(8, 256),
        3,
        "qwen35's query_groups=8/head_dim=256 shape must clamp the compiled cap down to what \
         the 32768-byte threadgroup budget actually admits"
    );
}

/// `render_cached_attention`'s single-range dynamic path must never
/// declare more `shared_m`/`shared_l`/`shared_o` threadgroup bytes than
/// [`CACHED_ATTENTION_THREADGROUP_MEMORY_BYTES`] admits, for any shape
/// this crate can bind -- the assertion this whole cap exists to
/// guarantee, checked directly against the rendered source rather than
/// inferred from the cap function alone.
#[test]
fn render_cached_attention_never_declares_past_the_threadgroup_budget() {
    let mut bound = cached_attention_op_dynamic(0, 512);
    let BoundOpKind::CachedAttention {
        query_groups,
        head_dim,
        rotary_dim,
        ..
    } = &mut bound.kind
    else {
        unreachable!("cached_attention_op_dynamic always returns a CachedAttention kind");
    };
    *query_groups = 8;
    *head_dim = 256;
    *rotary_dim = 256;

    let source = render_cached_attention(&bound, "entry", NumericPolicy::llama_relaxed(), None)
        .expect("qwen35-shaped single-range dynamic attention renders");
    let cap = effective_context_chunk_cap(8, 256);
    assert!(cap < crate::sized::ATTENTION_CONTEXT_CHUNK_CAP);
    let declared_bytes = 4 * 8 * cap * (256 + 2);
    assert!(
        declared_bytes <= crate::sized::CACHED_ATTENTION_THREADGROUP_MEMORY_BYTES,
        "declared shared_m/shared_l/shared_o bytes ({declared_bytes}) must stay within the \
         threadgroup budget"
    );
    assert!(
        source.contains(&format!("constexpr long cap = {cap};")),
        "rendered source must declare the SAME effective cap this test computed"
    );
}

/// The same gate, exercised through the real emitter
/// ([`render_cached_attention`]) instead of `context_chunks_for` in
/// isolation -- the rendered kernel source must not contain the
/// cross-simdgroup merge block under `BitExact`, and must contain it
/// once the caller opts up.
#[test]
fn render_cached_attention_omits_the_merge_block_under_bit_exact_policy() {
    let mut bound = cached_attention_op();
    let BoundOpKind::CachedAttention {
        cached_key_rows,
        new_key_rows,
        ..
    } = &mut bound.kind
    else {
        unreachable!("cached_attention_op always returns a CachedAttention kind");
    };
    *cached_key_rows = 48;
    *new_key_rows = 16;

    let rejected = render_cached_attention(&bound, "entry", NumericPolicy::bit_exact(), None)
        .expect("bit_exact() still renders -- it falls back to the single-pass kernel");
    let admitted = render_cached_attention(&bound, "entry", NumericPolicy::llama_relaxed(), None)
        .expect("llama_relaxed() renders the cross-simdgroup merge kernel");

    assert!(
        !rejected.contains("merged_max"),
        "bit_exact() must never reassociate the online-softmax fold across simdgroups"
    );
    assert!(
        admitted.contains("merged_max"),
        "llama_relaxed() is expected to emit the cross-simdgroup merge block"
    );
}

/// Redesign §4c's own inert proof: `bit_exact()` renders the split
/// kernel's SOURCE and BINDINGS exactly as `render_cached_attention`
/// already did before `ContextSplitMerge` existed (no `attn_scratch`,
/// no `Binding::Scratch`, still a single `Binding::Output`), and emits
/// no companion merge kernel at all. `llama_relaxed()` is the ONLY
/// policy that changes either: the split kernel's final store moves to
/// `attn_scratch` and its output binding becomes `Binding::Scratch`,
/// and `emit_cached_attention_merge` returns the companion kernel that
/// reads that scratch layout back and writes the real output. 256 keys
/// (`omega-runtime.toml`'s `keys_per_split_at_scale = 128`, ROW 383) is
/// deliberately past the split threshold under EITHER policy that admits
/// the rewrite --
/// `cached_attention_merge_needed` now takes context length, not just
/// policy (its own doc), so a fixture at or below `keys_per_split`
/// would stay single-dispatch even under `llama_relaxed`, proving
/// nothing about the two-dispatch form this test exists to check.
#[test]
fn cached_attention_two_dispatch_form_is_inert_under_bit_exact() {
    let mut bound = cached_attention_op_dynamic(200, 56);
    let BoundOpKind::CachedAttention {
        head_dim,
        rotary_dim,
        ..
    } = &mut bound.kind
    else {
        unreachable!("cached_attention_op_dynamic always returns a CachedAttention kind");
    };
    // multiple of 8, `render_cached_attention`'s own alignment
    // requirement once `block_width_for` admits `TreeReduce`
    // (`llama_relaxed()` below) -- `AttentionBlockMisaligned`'s own doc.
    *head_dim = 8;
    *rotary_dim = 8;

    let bit_exact_kernel = emit(&bound, NumericPolicy::bit_exact())
        .expect("bit_exact() still renders the single-dispatch kernel");
    assert!(
        !bit_exact_kernel.source.contains("attn_scratch"),
        "bit_exact() must render the byte-identical, pre-redesign kernel body"
    );
    assert!(
        bit_exact_kernel
            .bindings
            .iter()
            .any(|binding| matches!(binding, Binding::Output(node) if *node == bound.node)),
        "bit_exact() must still bind its own node as a real Binding::Output"
    );
    assert!(
        !bit_exact_kernel
            .bindings
            .iter()
            .any(|binding| matches!(binding, Binding::Scratch)),
        "bit_exact() must never bind a scratch slot"
    );
    assert!(
        emit_cached_attention_merge(&bound, NumericPolicy::bit_exact())
            .expect("emit_cached_attention_merge never errors on a well-formed op")
            .is_none(),
        "bit_exact() must not need a merge dispatch at all"
    );

    let relaxed_kernel = emit(&bound, NumericPolicy::llama_relaxed())
        .expect("llama_relaxed() renders the split kernel");
    assert!(
        relaxed_kernel.source.contains("attn_scratch"),
        "llama_relaxed() must write its final partial into scratch, not `out`"
    );
    assert!(
        relaxed_kernel
            .bindings
            .iter()
            .any(|binding| matches!(binding, Binding::Scratch)),
        "llama_relaxed()'s split kernel binds a scratch slot instead of Binding::Output"
    );
    assert!(
        !relaxed_kernel
            .bindings
            .iter()
            .any(|binding| matches!(binding, Binding::Output(_))),
        "llama_relaxed()'s split kernel must not ALSO claim to write the real output"
    );

    let merge_kernel = emit_cached_attention_merge(&bound, NumericPolicy::llama_relaxed())
        .expect("emit_cached_attention_merge never errors on a well-formed op")
        .expect("llama_relaxed() needs a companion merge dispatch");
    assert!(merge_kernel.entry.ends_with("_merge"));
    assert_eq!(
        merge_kernel.bindings,
        alloc::vec![
            Binding::Scratch,
            Binding::Output(bound.node),
            Binding::Uniforms
        ],
        "the merge kernel reads the split's scratch and writes the real output"
    );
}

/// Redesign §4c, item 3, corrected by ROW 385: a ROW 376-scoreboard-shaped
/// context (40 keys) renders the single, byte-identical-in-STRUCTURE
/// kernel under EITHER policy now -- [`cached_attention_merge_needed`]
/// additionally requires `context_length >= ATTENTION_SPLIT_KEYS_PER_
/// SPLIT_AT_SCALE` (128), so a 40-key context never engages the scratch
/// hop regardless of what the lowered small-divisor branch would
/// report in isolation. ROW 381's split form measured faster at this
/// window than the byte-identical sequential body (36.1us vs 43.6us
/// bare), but ROW 385 supersedes it: the per-query-head grid
/// ([`BoundOp::attention_per_query_head_grid`]) is the mechanism that wins
/// this window now, by giving the GPU more, narrower threadgroups to
/// schedule instead of a second dispatch to pay for.
#[test]
fn forty_key_plan_uses_the_per_query_head_grid_with_no_merge_under_either_policy() {
    let mut bound = cached_attention_op_dynamic(32, 8);
    let BoundOpKind::CachedAttention {
        head_dim,
        rotary_dim,
        ..
    } = &mut bound.kind
    else {
        unreachable!("cached_attention_op_dynamic always returns a CachedAttention kind");
    };
    *head_dim = 8;
    *rotary_dim = 8;

    for policy in [NumericPolicy::bit_exact(), NumericPolicy::llama_relaxed()] {
        let kernel = emit(&bound, policy).expect("a 40-key context always renders");
        assert!(
            !kernel.source.contains("attn_scratch"),
            "a 40-key context must never engage the scratch hop under {policy:?}"
        );
        assert!(
            kernel
                .source
                .contains("long kv_head_and_group = (long)tgid % (kv_heads * query_groups);"),
            "a 40-key context must decode `group` off `tgid`, not shared threadgroup memory, \
             under {policy:?}"
        );
        assert!(
            emit_cached_attention_merge(&bound, policy)
                .expect("emit_cached_attention_merge never errors on a well-formed op")
                .is_none(),
            "a 40-key context must never need a companion merge dispatch under {policy:?}"
        );
    }
}

/// ROW 385: below the split-at-scale knee the per-query-head grid must
/// widen the THREADGROUP COUNT by `query_groups`, never the total thread
/// count -- [`grid_threads`] is untouched by this feature by
/// construction ([`BoundOp::attention_per_query_head_grid`]'s own doc), so
/// this is the one source of truth that the reshaping is real: the same
/// total threads land in more, narrower threadgroups instead of fewer,
/// wider ones.
#[test]
fn per_query_head_grid_narrows_threadgroup_width_without_changing_total_threads() {
    let mut narrow = cached_attention_op_dynamic(32, 8);
    let BoundOpKind::CachedAttention {
        head_dim,
        rotary_dim,
        query_groups,
        ..
    } = &mut narrow.kind
    else {
        unreachable!("cached_attention_op_dynamic always returns a CachedAttention kind");
    };
    *head_dim = 8;
    *rotary_dim = 8;
    *query_groups = 4;

    let mut wide = narrow.clone();
    let BoundOpKind::CachedAttention {
        cached_key_rows,
        new_key_rows,
        ..
    } = &mut wide.kind
    else {
        unreachable!("cached_attention_op_dynamic always returns a CachedAttention kind");
    };
    // Structural `cached_key_rows == 0` (the real single-range
    // invariant, `cached_attention_op_dynamic`'s own doc) -- the past-
    // the-knee 256-key total this test's own doc names lands entirely
    // in `new_key_rows`.
    *cached_key_rows = 0;
    *new_key_rows = 256;

    let narrow = lowered(&narrow, NumericPolicy::bit_exact(), &EmitKnobs::default());
    let wide = lowered(&wide, NumericPolicy::bit_exact(), &EmitKnobs::default());
    let quantized: Vec<Option<Codec>> = Vec::new();
    let narrow_width = tiled_gemm_threadgroup_width(
        &narrow,
        &quantized,
        NumericPolicy::bit_exact(),
        &EmitKnobs::default(),
    )
    .expect("threadgroup width resolves for a lowered op")
    .expect("a CachedAttention op always has a threadgroup width");
    let wide_width = tiled_gemm_threadgroup_width(
        &wide,
        &quantized,
        NumericPolicy::bit_exact(),
        &EmitKnobs::default(),
    )
    .expect("threadgroup width resolves for a lowered op")
    .expect("a CachedAttention op always has a threadgroup width");
    assert_eq!(
        wide_width,
        4 * narrow_width,
        "past the knee (256 keys) the width must still carry the full query_groups factor \
         (4x the below-the-knee width): narrow={narrow_width} wide={wide_width}"
    );

    let narrow_threads = grid_threads(
        &narrow,
        &quantized,
        NumericPolicy::bit_exact(),
        &EmitKnobs::default(),
    )
    .expect("a CachedAttention op always has a thread count");
    let wide_threads = grid_threads(
        &wide,
        &quantized,
        NumericPolicy::bit_exact(),
        &EmitKnobs::default(),
    )
    .expect("a CachedAttention op always has a thread count");
    assert_eq!(
        narrow_threads, wide_threads,
        "total dispatched threads must be identical across the knee -- only the \
         threadgroup width narrows, never grid_threads' own total: narrow={narrow_threads} \
         wide={wide_threads}"
    );
}

/// Past the knee the shared form launches `query_groups * cap * 32` lanes in one threadgroup; at
/// 8 query groups and head_dim 128 that is 1024, wider than the 576 the pipeline reports, so
/// `lower` keeps the per-query-head grid there and the width stays `cap * 32`. Four groups
/// (512 lanes) is the control that fits and keeps the shared form.
#[test]
fn lowering_keeps_the_per_query_head_grid_past_the_knee_when_the_shared_width_exceeds_the_limit() {
    let policy = NumericPolicy::bit_exact();
    let knobs = EmitKnobs::default();
    let quantized: Vec<Option<Codec>> = Vec::new();
    let widths = [(4_u64, false), (8, true)].map(|(groups, per_query_head)| {
        let mut op = cached_attention_op_dynamic(0, 160);
        let BoundOpKind::CachedAttention {
            head_dim,
            rotary_dim,
            query_groups,
            ..
        } = &mut op.kind
        else {
            unreachable!("cached_attention_op_dynamic always returns a CachedAttention kind");
        };
        *head_dim = 128;
        *rotary_dim = 128;
        *query_groups = groups;
        let op = lowered(&op, policy, &knobs);
        assert_eq!(
            op.attention_per_query_head_grid, per_query_head,
            "query_groups {groups} at 160 keys"
        );
        let width = tiled_gemm_threadgroup_width(&op, &quantized, policy, &knobs)
            .expect("threadgroup width resolves for a lowered op")
            .expect("a CachedAttention op always has a threadgroup width");
        assert!(
            width
                <= u64::from(
                    executes()
                        .attention_group_threads_max
                        .expect("metal facts state the attention group limit"),
                ),
            "query_groups {groups}: width {width} is past the limit one pipeline can run"
        );
        let entry = emit(&op, policy)
            .expect("the single-range form renders")
            .entry;
        assert!(
            entry.ends_with(&format!("_qh{}", u8::from(per_query_head))),
            "query_groups {groups}: entry {entry} must name the lowered grid"
        );
        width
    });
    let lanes = effective_context_chunk_cap(4, 128) * crate::sized::SIMD_WIDTH;
    assert_eq!(
        widths,
        [4 * lanes, lanes],
        "shared form at 4 groups, per-query-head at 8"
    );
}

/// A device stating no attention group limit is never width-limited, so eight query groups past
/// the knee keep the shared form that Metal's 512-thread fact turns into one head per group.
#[test]
fn lowering_keeps_the_shared_attention_group_when_the_device_states_no_width_limit() {
    let mut op = cached_attention_op_dynamic(0, 160);
    let BoundOpKind::CachedAttention {
        head_dim,
        query_groups,
        ..
    } = &mut op.kind
    else {
        unreachable!("cached_attention_op_dynamic always returns a CachedAttention kind");
    };
    *head_dim = 128;
    *query_groups = 8;
    let mut limited = [op.clone()];
    let mut unlimited = [op];

    lower(&mut limited, NumericPolicy::bit_exact(), &executes());
    lower(
        &mut unlimited,
        NumericPolicy::bit_exact(),
        &executes().with_attention_group_threads_max(None),
    );

    assert!(limited[0].attention_per_query_head_grid);
    assert!(!unlimited[0].attention_per_query_head_grid);
}

/// Redesign §4c, item 1: the split kernel's own slice formula and
/// scratch index expression, read straight out of the emitted MSL text
/// -- an off-by-one in either is a device OOB write (design risk 3), so
/// this pins the exact rendered arithmetic rather than trusting the
/// hand-derivation.
#[cfg(not(feature = "metal-attn-split-decode"))]
#[test]
fn split_kernel_emits_the_slice_formula_and_scratch_index() {
    let mut bound = cached_attention_op_dynamic(200, 56);
    let BoundOpKind::CachedAttention {
        head_dim,
        rotary_dim,
        ..
    } = &mut bound.kind
    else {
        unreachable!("cached_attention_op_dynamic always returns a CachedAttention kind");
    };
    *head_dim = 8;
    *rotary_dim = 8;

    let source = render_cached_attention(&bound, "entry", NumericPolicy::llama_relaxed(), None)
        .expect("llama_relaxed renders the split kernel for a 256-key context");

    assert!(
        source.contains("uint tgid [[threadgroup_position_in_grid]]"),
        "the split kernel must read its threadgroup index off Metal's own coordinate"
    );
    assert!(
        source.contains(
            "long slice_len = (live + splits - 1L) / splits;\n    long lo = split * slice_len;\n    long hi = min(lo + slice_len, live);"
        ),
        "the slice formula must be exactly ceil_div(live, splits), [lo, hi)"
    );
    assert!(
        source.contains("long scratch_index = (query_index * splits + split) * (2L + head_dim);"),
        "the scratch write must index by (query_index * splits + split) using the LIVE \
         u.splits value cached_attention_scratch_len sized the buffer with, not the \
         compiled ATTENTION_SPLIT_MAX -- ROW: production, 2026-09-07, striding by the \
         compiled max wrote past every query_index > 0's allocated slot"
    );
    assert!(
        source.contains("constexpr long grid_splits = 32;"),
        "the decode modulus must be the compiled grid multiplier (ATTENTION_SPLIT_MAX = 32 \
         here), the SAME constant grid_threads widened the dispatch by -- never the live \
         u.splits, or a tgid the widened grid always dispatches decodes a query_row past \
         the real row count"
    );
    assert!(
        source.contains("long split = query_row_and_split % grid_splits;")
            && source.contains("long query_row = query_row_and_split / grid_splits;"),
        "query_row/split must divide out grid_splits, not the live splits field"
    );
    assert!(
        source.contains("if (split >= splits) { return; }"),
        "an idle split (split >= the live u.splits) must return before touching Q/K/V or \
         scratch -- the merge kernel already reads only i < u.splits, so it must not write \
         an identity partial either"
    );
    assert!(
        source.contains("long slice_start = lo + chunk;"),
        "the block-staged walk (llama_relaxed grants TreeReduce too) must start from this \
         threadgroup's own [lo, hi) slice, not the whole live range"
    );

    let sequential_source =
        render_cached_attention(&bound, "entry", NumericPolicy::default(), None)
            .expect("bit_exact still renders (splits collapse to 1, but the shape is shared)");
    assert!(
        sequential_source.contains("for (long key = lo + chunk; key < hi; key += chunks)"),
        "the strictly-sequential per-key walk must be bounded to this threadgroup's own \
         [lo, hi) slice"
    );
}

/// Redesign §4c: the merge kernel's own combine, read straight out of
/// the emitted MSL text -- `simd_max`/`simd_sum` over the up-to-32
/// per-split partials, exactly llama.cpp's `kernel_flash_attn_ext_vec_
/// reduce` shape (`ggml-metal-ops.cpp:2063-2097` on `origin/master`).
#[cfg(not(feature = "metal-attn-split-decode"))]
#[test]
fn merge_kernel_emits_the_online_softmax_combine() {
    let bound = cached_attention_op_dynamic(200, 56);
    let source =
        render_cached_attention_merge(&bound, "entry").expect("the merge kernel always renders");

    assert!(source.contains("long splits = u.splits;"));
    assert!(source.contains("float global_max = simd_max(own_max);"));
    assert!(source.contains("float total_sum = simd_sum(own_weight * own_sum);"));
    assert!(
        source.contains("for (long split = 0; split < splits; split++)"),
        "each lane's own dimensions must accumulate over every live split"
    );
}

/// Redesign §5 option 2, the ROW 369 residual this closes: crossing a
/// `kv-capacity-bucket` boundary (39 rows of compiled capacity vs. 71)
/// on the single-range fused (dynamic) path must neither change
/// `entry_name` (the plan-cache key) nor the rendered MSL text -- both
/// values now depend only on the compiled MAXIMUM chunk count (`cap`),
/// never the live capacity, so one compiled `MTLComputePipelineState`
/// serves both buckets and `pipeline_compile_ms` never fires again at a
/// crossing (ROW 369's own residual, item 3).
#[test]
fn dynamic_cached_attention_kernel_identity_is_stable_across_kv_capacity_buckets() {
    let smaller_bucket = cached_attention_op_dynamic(32, 7); // capacity 39
    let larger_bucket = cached_attention_op_dynamic(64, 7); // capacity 71
    // `cached_attention_op_dynamic` folds both arguments into
    // `new_key_rows` alone (`cached_key_rows` stays the real, structural
    // `0` every single-range op carries) -- the compiled capacity this
    // test crosses is that SUM, so the fixture-sanity check reads it off
    // `new_key_rows`, not `cached_key_rows`.
    assert_ne!(
        match &smaller_bucket.kind {
            BoundOpKind::CachedAttention { new_key_rows, .. } => *new_key_rows,
            _ => unreachable!(),
        },
        match &larger_bucket.kind {
            BoundOpKind::CachedAttention { new_key_rows, .. } => *new_key_rows,
            _ => unreachable!(),
        },
        "the fixture must actually cross a different compiled capacity"
    );

    let knobs = EmitKnobs::default();
    let smaller_name = entry_name(
        &lowered(&smaller_bucket, NumericPolicy::bit_exact(), &knobs),
        NumericPolicy::bit_exact(),
    );
    let larger_name = entry_name(
        &lowered(&larger_bucket, NumericPolicy::bit_exact(), &knobs),
        NumericPolicy::bit_exact(),
    );
    assert_eq!(
        smaller_name, larger_name,
        "kernel identity must be capacity-free on the dynamic path: got {smaller_name:?} \
         vs {larger_name:?}"
    );
    assert!(
        !smaller_name.contains("_c32") && !smaller_name.contains("_n7"),
        "row-count tokens must not appear in the dynamic path's entry name: {smaller_name:?}"
    );

    let smaller_source =
        render_cached_attention(&smaller_bucket, "entry", NumericPolicy::default(), None)
            .expect("smaller bucket renders");
    let larger_source =
        render_cached_attention(&larger_bucket, "entry", NumericPolicy::default(), None)
            .expect("larger bucket renders");
    assert_eq!(
        smaller_source, larger_source,
        "the generated MSL text itself must be capacity-free on the dynamic path"
    );
    assert!(
        smaller_source.contains("shared_m["),
        "the merge block is always present in the unified dynamic body"
    );
    assert!(
        smaller_source.contains("if (chunk < chunks)"),
        "chunk activity is a runtime guard, not a compile-time branch"
    );
    assert!(
        !smaller_source.contains("constexpr long context_chunks"),
        "context_chunks must be a runtime uniform, never baked as constexpr, \
         on the dynamic path"
    );
}

/// §4b's `block_width == 1` arm ([`block_width_for`] under `bit_exact`,
/// where `NumericRewrite::TreeReduce` is rejected) must render the exact
/// strictly-sequential per-key body -- never the `ss[]`-staged,
/// `simd_shuffle_down`-reducing block body -- so a `bit_exact` plan's
/// generated MSL text never regresses onto the reassociated path.
#[test]
fn block_width_one_renders_the_strictly_sequential_body_never_the_block_staged_one() {
    let bound = cached_attention_op_dynamic(32, 7);

    let source = render_cached_attention(&bound, "entry", NumericPolicy::bit_exact(), None)
        .expect("bit_exact renders");

    assert!(
        !source.contains("block_width"),
        "bit_exact (block_width=1) must not emit the block-staging constant"
    );
    assert!(
        !source.contains("simd_shuffle_down"),
        "bit_exact (block_width=1) must not emit the block's tree-reduce shuffles"
    );
    assert!(
        source.contains("simd_broadcast_first(simd_sum(partial_score))"),
        "bit_exact (block_width=1) must still emit today's per-key simd_sum reduce"
    );
}

/// §4b's `block_width > 1` arm ([`block_width_for`] under
/// `llama_relaxed`, which grants `NumericRewrite::TreeReduce`) must
/// render the block-staged Q·K/softmax/V body: `ss[]` staging, the
/// 8-lane `simd_shuffle_down` tree reduce, and a `simd_max`/`simd_sum`
/// combine fired once per 32-lane sub-block rather than once per key.
#[test]
fn block_width_above_one_renders_the_block_staged_body_under_llama_relaxed() {
    let mut bound = cached_attention_op_dynamic(32, 7);
    let BoundOpKind::CachedAttention {
        head_dim,
        rotary_dim,
        ..
    } = &mut bound.kind
    else {
        unreachable!("cached_attention_op_dynamic always returns a CachedAttention kind");
    };
    *head_dim = 8; // a multiple of 8, so the float4 K/Q loads stay aligned
    *rotary_dim = 8;

    let source = render_cached_attention(&bound, "entry", NumericPolicy::llama_relaxed(), None)
        .expect("llama_relaxed renders the block-staged body for an aligned head_dim");

    assert!(
        source.contains("block_width"),
        "the block-staging constant must be emitted"
    );
    assert!(
        source.contains("threadgroup float ss["),
        "scores must stage into ss[]"
    );
    assert!(
        source.contains("simd_shuffle_down(partial_score, 4)"),
        "the Q*K reduce must tree-reduce over the 8-lane key group"
    );
    assert!(
        source.contains("simd_max("),
        "one simd_max per 32-lane sub-block"
    );
    assert!(
        !source.contains("simd_broadcast_first(simd_sum(partial_score)) * scale"),
        "the block-staged body must not keep the old per-key reduce expression"
    );
}

/// §4b's V-accumulate port (this crate's `attention-kernel-design.md`
/// §4b, llama's `kernel_flash_attn_ext_vec` register form,
/// ggml-metal.metal:4125-4197): once `head_dim` is a multiple of 32 the
/// block-staged body must load V as `float4` per `tx` lane and fold the
/// four `ty` groups' partial sums back together with a `simd_shuffle_xor`
/// cross-group reduce, rather than the scalar per-key V loop the
/// smaller/unaligned `head_dim` fixtures above still render.
#[test]
fn block_staged_v_accumulate_uses_float4_and_a_cross_ty_reduce_when_aligned() {
    let mut bound = cached_attention_op_dynamic(32, 7);
    let BoundOpKind::CachedAttention {
        head_dim,
        rotary_dim,
        ..
    } = &mut bound.kind
    else {
        unreachable!("cached_attention_op_dynamic always returns a CachedAttention kind");
    };
    *head_dim = 32; // a multiple of 32, so the V float4 loads stay aligned
    *rotary_dim = 32;

    let source = render_cached_attention(&bound, "entry", NumericPolicy::llama_relaxed(), None)
        .expect("llama_relaxed renders the block-staged body for a 32-aligned head_dim");

    assert!(
        source.contains("float4* v4 = (device const float4*)((cached ? in6 : in7) + kbase * 2)"),
        "V must be reinterpreted as a float4 pointer at the same kbase * 2 offset the \
         scalar form used"
    );
    assert!(
        source.contains("v_acc[register_index] += valid ? float4(v4[(long)tx + 8L * register_index]) * key_weight"),
        "each tx lane accumulates its own float4 chunk of V, weighted by its ty group's own key"
    );
    assert!(
        source.contains("v_acc[register_index] += simd_shuffle_xor(v_acc[register_index], 8)")
            && source
                .contains("v_acc[register_index] += simd_shuffle_xor(v_acc[register_index], 16)"),
        "the four ty groups' partials must be folded together by a butterfly \
         simd_shuffle_xor reduce (strides 8 then 16), not left un-combined"
    );
    assert!(
        !source.contains(
            "weighted[local_dimension] += key_weight * (cached ? in6[kbase * 2 + dimension] : in7[kbase * 2 + dimension]);"
        ),
        "an aligned head_dim must not keep the scalar per-key V loop the unaligned fixtures use"
    );
}

/// The scalar V-accumulate fallback (§4b: `head_dim` not a multiple of
/// 32) must still be exactly today's per-key loop, byte for byte --
/// `block_width_above_one_renders_the_block_staged_body_under_llama_relaxed`
/// covers the Q·K side at this same `head_dim = 8`; this pins the V side.
#[test]
fn block_staged_v_accumulate_falls_back_to_scalar_when_head_dim_not_32_aligned() {
    let mut bound = cached_attention_op_dynamic(32, 7);
    let BoundOpKind::CachedAttention {
        head_dim,
        rotary_dim,
        ..
    } = &mut bound.kind
    else {
        unreachable!("cached_attention_op_dynamic always returns a CachedAttention kind");
    };
    *head_dim = 8; // multiple of 8 (Q/K stays aligned) but not of 32
    *rotary_dim = 8;

    let source = render_cached_attention(&bound, "entry", NumericPolicy::llama_relaxed(), None)
        .expect("llama_relaxed renders the block-staged body for an unaligned head_dim");

    assert!(
        source.contains(
            "weighted[local_dimension] += key_weight * (cached ? in6[kbase * 2 + dimension] : in7[kbase * 2 + dimension]);"
        ),
        "an unaligned head_dim must keep the scalar per-key V loop"
    );
    assert!(
        !source.contains("simd_shuffle_xor"),
        "an unaligned head_dim must never emit the float4 cross-ty reduce"
    );
}

/// `bit_exact()` still withholds [`NumericRewrite::ContextSplitMerge`]
/// at the scoreboard window (40 keys) regardless of `keys_per_split` --
/// bit-identical output has no split/merge path at all under that
/// policy. Under `llama_relaxed()`, ROW 381 lowered `omega-runtime.toml`'s
/// `[attention_splits] keys_per_split` from 128 to 16 (measured 36.1us
/// vs 43.6us bare at this window, beyond 2x CoV), so this window now
/// DOES split: `ceil(40/16) = 3`, not the old single-threadgroup form.
#[test]
fn forty_keys_stays_one_split_under_bit_exact_but_splits_under_llama_relaxed() {
    assert_eq!(lowered_splits(40, NumericPolicy::bit_exact()), Some(1));
    assert_eq!(lowered_splits(40, NumericPolicy::llama_relaxed()), Some(3));
}

fn lowered_splits(keys: u64, policy: NumericPolicy) -> Option<u32> {
    lowered(
        &cached_attention_op_dynamic(0, keys),
        policy,
        &EmitKnobs::default(),
    )
    .attention_splits
}

/// `bit_exact()` withholds `ContextSplitMerge` regardless of context
/// length -- the split kernel-plus-merge machinery must never engage
/// under a policy that demands bit-identical output, the same
/// `admit`-rejects-so-fall-back-to-`1` shape [`context_chunks_for`]/
/// [`block_width_for`] already use.
#[test]
fn long_contexts_stay_one_split_under_bit_exact() {
    assert_eq!(lowered_splits(512, NumericPolicy::bit_exact()), Some(1));
    assert_eq!(lowered_splits(4096, NumericPolicy::bit_exact()), Some(1));
}

/// `llama_relaxed()` grants reassociation, clearing
/// `ContextSplitMerge`, so ROW 376's longer decode shapes (512/4096
/// keys) must split across more than one threadgroup -- the whole
/// point of the port: more of the GPU's 32 cores get a share of one
/// attention op on the contexts where today's 8-threadgroup dispatch
/// (`query_rows * kv_heads` for openchat's shape) leaves most of the
/// GPU idle.
#[test]
fn long_contexts_split_across_more_than_one_threadgroup_under_llama_relaxed() {
    let splits_512 = lowered_splits(512, NumericPolicy::llama_relaxed())
        .expect("metal states the attention split facts");
    let splits_4096 = lowered_splits(4096, NumericPolicy::llama_relaxed())
        .expect("metal states the attention split facts");
    assert!(
        splits_512 > 1,
        "512 keys (4x omega-runtime.toml's 128-key keys_per_split_at_scale) must split; got {splits_512}"
    );
    assert!(splits_4096 > 1, "4096 keys must split; got {splits_4096}");
    assert!(
        splits_4096 >= splits_512,
        "a longer context must never split into FEWER threadgroups than a shorter one"
    );
}

/// ROW 383's own knee, pinned at the five lengths its own log row
/// tabulates: below `keys_per_split_at_scale` (128) the small divisor
/// (16) applies (40 keys -> 3 splits, ROW 381's decode-window win,
/// unchanged); at or above it the large divisor (128, the ORIGINAL
/// pre-ROW-381 value) applies, which is what measured fastest at 512
/// keys (splits=4, 89.5us bare vs 170-177us at 8/16/32) and reaches the
/// SAME split count (32) as the small divisor already did once clamped
/// to `max` at 4096 keys, so nothing regresses at scale.
#[test]
fn splits_for_has_a_knee_at_the_scaled_divisor_threshold() {
    let relaxed = NumericPolicy::llama_relaxed();
    assert_eq!(lowered_splits(40, relaxed), Some(3));
    assert_eq!(lowered_splits(256, relaxed), Some(2));
    assert_eq!(lowered_splits(512, relaxed), Some(4));
    assert_eq!(lowered_splits(1024, relaxed), Some(8));
    assert_eq!(lowered_splits(4096, relaxed), Some(32));
}

/// `ATTENTION_SPLIT_MAX` (`omega-runtime.toml`'s `[attention_splits].max`,
/// default 32) is a hard ceiling regardless of how long the context
/// grows -- the compiled dispatch always issues exactly this many
/// threadgroups per `(query_row, kv_head)` pair on the dynamic path
/// (`grid_threads`'s own doc), so the live count this function returns
/// can never exceed it without under-provisioning the grid.
#[test]
fn split_count_never_exceeds_the_compiled_maximum() {
    let splits = lowered_splits(1_000_000, NumericPolicy::llama_relaxed());
    assert_eq!(
        splits.map(u64::from),
        Some(crate::sized::ATTENTION_SPLIT_MAX)
    );
}

/// [`EmitError::AttentionBlockMisaligned`]'s own reachable gate: a
/// `head_dim` not a multiple of 8 leaves `head_dim / 2` not a multiple
/// of 4, so the block-staged body's `float4` K/Q reinterpretation would
/// read past an unaligned offset -- rejected here, named, rather than
/// emitted.
#[test]
fn block_staged_attention_rejects_a_head_dim_not_a_multiple_of_eight() {
    let mut bound = cached_attention_op_dynamic(32, 7);
    let BoundOpKind::CachedAttention {
        head_dim,
        rotary_dim,
        ..
    } = &mut bound.kind
    else {
        unreachable!("cached_attention_op_dynamic always returns a CachedAttention kind");
    };
    *head_dim = 12; // not a multiple of 8
    *rotary_dim = 12;

    let error = render_cached_attention(&bound, "entry", NumericPolicy::llama_relaxed(), None)
        .expect_err("a misaligned head_dim must be rejected under the block-staged policy");

    assert_eq!(
        error,
        EmitError::AttentionBlockMisaligned {
            node: bound.node,
            head_dim: 12,
        }
    );
}

/// Candidate B's fused softmax op (`BoundOpKind::CachedSoftmaxWeights`'s own
/// doc): three operands collapsed to exactly the axes `run_cached_softmax_
/// weights` reads -- `cached_scores` at `[key, row]` (KEY-outer/ROW-inner,
/// `stride(key) == attention_rows`, `stride(row) == 1`, the real R9-dump
/// shape that CPU evaluator's own doc records, bug 1's fix), `new_scores`
/// at `[row]`, `new_value` at `[row, dim]` (ROW-outer/DIM-inner). `node`'s
/// own output extents follow the same dense `[cached_key_rows,
/// attention_rows]` convention that evaluator's doc names for 154.
fn cached_softmax_weights_op(attention_rows: u64, cached_key_rows: u64, head_dim: u64) -> BoundOp {
    let operands = vec![
        (
            NodeId(0),
            Layout {
                base: 0,
                strides: vec![attention_rows as i64, 1].into(),
            },
            None,
            None,
        ),
        (
            NodeId(1),
            Layout {
                base: 0,
                strides: vec![1].into(),
            },
            None,
            None,
        ),
        (
            NodeId(2),
            Layout {
                base: 0,
                strides: vec![head_dim as i64, 1].into(),
            },
            None,
            None,
        ),
    ];
    BoundOp::new(
        NodeId(3),
        DType::FLOAT32,
        vec![cached_key_rows, attention_rows],
        BoundOpKind::CachedSoftmaxWeights {
            operands,
            cached_weight_sum: NodeId(4),
            new_weight_sum: NodeId(5),
            new_attended: NodeId(6),
            cached_key_rows,
            new_key_rows: 1,
            query_rows: 1,
            attention_rows,
            head_dim,
        },
    )
}

/// `render_cached_softmax_weights` is deterministic over its `BoundOp`
/// (`emit_is_deterministic_byte_equal`'s own doc establishes the same
/// property for the general `emit` entry point) at both the narrow
/// (`cached_key_rows == 32`, one physical simdgroup, the lowered
/// `reduce_width` stays at `SIMD_WIDTH`) and wide (`cached_key_rows == 512`,
/// the lowered `reduce_width` widens to 128, the cross-simdgroup
/// `threadgroup float partials{N}[...]` combine path) shapes -- two
/// independently constructed `BoundOp`s of the identical shape must render
/// byte-identical text, and the two shapes must render DIFFERENT text (the
/// wide shape's cooperative combine is structurally distinct from the
/// narrow shape's direct `simd_max`/`simd_sum`, `push_cooperative_fold`'s
/// own doc). Both texts are also saved to a temp dir as a readable artifact
/// of what got gated here.
#[cfg(feature = "metal")]
#[test]
fn cached_softmax_weights_render_is_deterministic_and_width_dependent() {
    let knobs = EmitKnobs::default();
    let lowered_op = |rows, cached| {
        lowered(
            &cached_softmax_weights_op(rows, cached, 256),
            NumericPolicy::bit_exact(),
            &knobs,
        )
    };
    let narrow_a = lowered_op(8, 32);
    let narrow_b = lowered_op(8, 32);
    let wide_a = lowered_op(8, 512);
    let wide_b = lowered_op(8, 512);

    let narrow_text_a = render_cached_softmax_weights(
        &narrow_a,
        "omega_cached_softmax_weights_c32_a8_d256",
        &knobs,
    )
    .expect("narrow shape renders");
    let narrow_text_b = render_cached_softmax_weights(
        &narrow_b,
        "omega_cached_softmax_weights_c32_a8_d256",
        &knobs,
    )
    .expect("narrow shape renders (second construction)");
    let wide_text_a =
        render_cached_softmax_weights(&wide_a, "omega_cached_softmax_weights_c512_a8_d256", &knobs)
            .expect("wide shape renders");
    let wide_text_b =
        render_cached_softmax_weights(&wide_b, "omega_cached_softmax_weights_c512_a8_d256", &knobs)
            .expect("wide shape renders (second construction)");

    assert_eq!(
        narrow_text_a, narrow_text_b,
        "narrow shape must render byte-identical text across constructions"
    );
    assert_eq!(
        wide_text_a, wide_text_b,
        "wide shape must render byte-identical text across constructions"
    );
    assert_ne!(
        narrow_text_a, wide_text_a,
        "narrow and wide shapes take structurally different cooperative-fold paths"
    );

    // narrow: one physical simdgroup, direct `simd_max`/`simd_sum`, no
    // threadgroup partials array.
    assert!(narrow_text_a.contains("simd_max(accumulator0)"));
    assert!(!narrow_text_a.contains("threadgroup float partials0"));
    // wide: the lowered `reduce_width` at 512 is 128 -> 4 simdgroups.
    assert!(wide_text_a.contains("threadgroup float partials0[4]"));
    assert!(wide_text_a.contains("threadgroup float partials1[4]"));

    let integration_dir = std::env::temp_dir().join("proxima-omega-softmax-render-parity");
    if std::fs::create_dir_all(&integration_dir).is_ok() {
        let _ = std::fs::write(integration_dir.join("softmax_c32.metal"), &narrow_text_a);
        let _ = std::fs::write(integration_dir.join("softmax_c512.metal"), &wide_text_a);
    }
}

/// `PROXIMA_SOFTMAX_RUNTIME_ROWS` unset (default) must reproduce the exact
/// kernel body emitted before this switch existed: the `struct Uniforms`
/// stays the one-word leaf shape, the entry opens with `(void)u;` (never a
/// `cached_key_rows` read), and every one of the three key-loop bounds
/// stays the compiled literal (`32`, not a variable read). This is the
/// literal tail `render_cached_softmax_weights` emits for
/// `cached_softmax_weights_op(8, 32, 256)`, captured against the pre-switch
/// renderer -- any future edit that moves so much as one byte of this text
/// with the switch off fails here.
#[test]
fn softmax_runtime_rows_default_off_is_byte_identical_to_the_literal_bound_emit() {
    let narrow = cached_softmax_weights_op(8, 32, 256);
    let knobs = EmitKnobs::default();
    let text =
        render_cached_softmax_weights(&narrow, "omega_cached_softmax_weights_c32_a8_d256", &knobs)
            .expect("narrow shape renders with the switch off");
    let expected_tail = "struct Uniforms { long total_elements; };\n\n\
kernel void omega_cached_softmax_weights_c32_a8_d256(\n\
\tdevice const float* cached_scores [[buffer(0)]],\n\
\tdevice const float* new_scores [[buffer(1)]],\n\
\tdevice const float* new_value [[buffer(2)]],\n\
\tdevice float* out [[buffer(3)]],\n\
\tconstant Uniforms& u [[buffer(4)]],\n\
\tdevice float* cached_weight_sum [[buffer(5)]],\n\
\tdevice float* new_weight_sum [[buffer(6)]],\n\
\tdevice float* new_attended [[buffer(7)]],\n\
\tuint local [[thread_position_in_threadgroup]],\n\
\tuint tg [[threadgroup_position_in_grid]])\n\
{\n\
\t(void)u;\n\
\tlong row = (long)tg;\n\n\
\tfloat accumulator0 = -INFINITY;\n\
\tbool seeded0 = false;\n\
\tfor (long key = (long)local; key < 32; key += 32) {\n\
\t\tlong offset = 0 + key * 8 + row * 1;\n\
\t\tfloat value = cached_scores[offset];\n\
\t\taccumulator0 = seeded0 ? max(accumulator0, value) : value;\n\
\t\tseeded0 = true;\n\
\t}\n\
\tfloat reduced0 = simd_max(accumulator0);\n\
\tthreadgroup float group_max_shared;\n\
\tif (local == 0u) { group_max_shared = reduced0; }\n\
\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
\tfloat group_max = group_max_shared;\n\n\
\tlong new_offset = 0 + row * 1;\n\
\tgroup_max = max(group_max, new_scores[new_offset]);\n\n\
\tfor (long key = (long)local; key < 32; key += 32) {\n\
\t\tlong offset = 0 + key * 8 + row * 1;\n\
\t\tfloat step0 = (cached_scores[offset] - group_max);\n\
\t\tout[key * 8 + row] = exp(step0);\n\
\t}\n\
\tthreadgroup_barrier(mem_flags::mem_device);\n\n\
\tfloat new_shifted = exp(new_scores[new_offset] - group_max);\n\n\
\tfloat accumulator1 = 0.0f;\n\
\tbool seeded1 = false;\n\
\tfor (long key = (long)local; key < 32; key += 32) {\n\
\t\tfloat value = out[key * 8 + row];\n\
\t\taccumulator1 = seeded1 ? (accumulator1 + value) : value;\n\
\t\tseeded1 = true;\n\
\t}\n\
\tfloat reduced1 = simd_sum(accumulator1);\n\
\tif (local == 0u) {\n\
\t\tcached_weight_sum[row] = reduced1;\n\
\t\tnew_weight_sum[row] = new_shifted;\n\
\t}\n\n\
\tfor (long dim = (long)local; dim < 256; dim += 32) {\n\
\t\tlong voffset = 0 + row * 256 + dim * 1;\n\
\t\tnew_attended[row * 256 + dim] = new_shifted * new_value[voffset];\n\
\t}\n\
}\n";
    assert!(
        text.ends_with(expected_tail),
        "switch-off emit must stay byte-identical to the literal-bound kernel:\n{text}"
    );
    let entry = entry_name_with_knobs(&narrow, NumericPolicy::bit_exact(), &knobs);
    assert_eq!(
        entry, "omega_cached_softmax_weights_c32_a8_d256",
        "switch-off entry name must keep the c{{n}} token"
    );
    let key = kernel_cache_key_with_knobs(&narrow, NumericPolicy::default(), &knobs)
        .expect("cache key computes with the switch off");
    assert!(
        key.contains("_c32_"),
        "switch-off cache key must keep the c{{n}} token: {key}"
    );
    assert!(
        !key.contains("rtrows"),
        "switch-off cache key must never carry the runtime-rows marker: {key}"
    );
}

/// `PROXIMA_SOFTMAX_RUNTIME_ROWS=1` must change exactly three things versus
/// the switch-off emit above: the `Uniforms` struct gains a `cached_key_rows`
/// field, the entry body reads it into a local instead of `(void)u;`, and
/// every key-loop bound becomes that local's name instead of the literal
/// `32` -- `width`, `attention_rows`, and `head_dim` stay compiled literals
/// either way. The entry name and cache key both drop the `c{n}` token and
/// carry `_rtrows` instead, so the two pipelines can never collide.
#[test]
fn softmax_runtime_rows_on_changes_only_the_bound_and_the_name() {
    let narrow = cached_softmax_weights_op(8, 32, 256);

    let off_knobs = EmitKnobs::default();
    let on_knobs = EmitKnobs::default().with_softmax_runtime_rows(true);
    let off_text = render_cached_softmax_weights(
        &narrow,
        "omega_cached_softmax_weights_c32_a8_d256",
        &off_knobs,
    )
    .expect("switch-off renders");
    let on_entry = entry_name_with_knobs(&narrow, NumericPolicy::bit_exact(), &on_knobs);
    let on_text =
        render_cached_softmax_weights(&narrow, &on_entry, &on_knobs).expect("switch-on renders");
    let on_key = kernel_cache_key_with_knobs(&narrow, NumericPolicy::default(), &on_knobs)
        .expect("switch-on cache key computes");
    let off_key = kernel_cache_key_with_knobs(&narrow, NumericPolicy::default(), &off_knobs)
        .expect("switch-off cache key computes");
    assert_ne!(
        off_key, on_key,
        "two sources that differ by the runtime-rows switch must not share a pipeline key"
    );

    assert_eq!(
        on_entry, "omega_cached_softmax_weights_rtrows_a8_d256",
        "switch-on entry name must drop c{{n}} and carry _rtrows"
    );
    assert!(
        on_key.contains("rtrows"),
        "switch-on cache key must carry the runtime-rows marker: {on_key}"
    );
    assert!(
        !on_key.contains("_c32_"),
        "switch-on cache key must drop the c{{n}} token: {on_key}"
    );

    assert!(
        on_text.contains("struct Uniforms { long total_elements; long cached_key_rows; };\n\n"),
        "switch-on must widen the Uniforms struct by one word:\n{on_text}"
    );
    assert!(
        on_text.contains("\tlong cached_key_rows = u.cached_key_rows;\n"),
        "switch-on must read cached_key_rows off the uniform buffer:\n{on_text}"
    );
    assert!(
        !on_text.contains("(void)u;"),
        "switch-on no longer leaves u unused:\n{on_text}"
    );
    let bound_count = on_text.matches("key < cached_key_rows; key += 32").count();
    assert_eq!(
        bound_count, 3,
        "all three key-loops must read the runtime bound, same stride/width as before:\n{on_text}"
    );
    assert!(
        !on_text.contains("key < 32;"),
        "switch-on must never leave a literal 32 loop bound behind:\n{on_text}"
    );
    // Only the entry name, the bound, and the uniform declaration differ --
    // every other line (the accumulation expressions, the cooperative fold,
    // the AV-fold tail) stays byte-for-byte the same text as the switch-off
    // emit, entry names normalized to a shared placeholder first.
    let off_normalized = off_text
        .replace(
            "omega_cached_softmax_weights_c32_a8_d256",
            "omega_cached_softmax_weights_TEST_PLACEHOLDER",
        )
        .replace("\t(void)u;\n", "")
        .replace(
            "for (long key = (long)local; key < 32; key += 32)",
            "for (long key = (long)local; key < cached_key_rows; key += 32)",
        );
    let on_normalized = on_text
        .replace(
            "omega_cached_softmax_weights_rtrows_a8_d256",
            "omega_cached_softmax_weights_TEST_PLACEHOLDER",
        )
        .replace(
            "struct Uniforms { long total_elements; long cached_key_rows; };\n\n",
            "struct Uniforms { long total_elements; };\n\n",
        )
        .replace("\tlong cached_key_rows = u.cached_key_rows;\n", "");
    assert_eq!(
        off_normalized, on_normalized,
        "switch-on must change only the entry name, the bound expression, and the uniform declaration"
    );
}

/// `emit_with_attention_variant` and `inspect_attention_variant` keep their
/// signatures on default knobs because a `CachedAttention` kernel reads none
/// of the emit switches: the same op under the default record and under a
/// record with every field moved renders one source, one entry and one key.
/// The control below must differ, or the equality would hold of any input.
#[test]
fn cached_attention_emit_and_key_do_not_depend_on_any_emit_knob() {
    let attention = cached_attention_op();
    let policy = NumericPolicy::default();
    let default_knobs = EmitKnobs::default();
    let moved_knobs = emit_knobs::every_knob_moved_by_the_builder();
    assert_ne!(
        default_knobs, moved_knobs,
        "the control record must differ from the default or this test proves nothing"
    );

    let default_kernel = emit_with_knobs(&attention, policy, &default_knobs)
        .expect("attention emits under the default knobs");
    let moved_kernel = emit_with_knobs(&attention, policy, &moved_knobs)
        .expect("attention emits under every knob moved");
    let default_key = kernel_cache_key_with_knobs(&attention, policy, &default_knobs)
        .expect("attention key under the default knobs");
    let moved_key = kernel_cache_key_with_knobs(&attention, policy, &moved_knobs)
        .expect("attention key under every knob moved");

    assert_eq!(default_kernel.source, moved_kernel.source);
    assert_eq!(default_kernel.entry, moved_kernel.entry);
    assert_eq!(default_key, moved_key);
}

/// A grid wider than the 32 bits of `uint gid [[thread_position_in_grid]]`
/// (Metal launches `threads mod 2^32` of it, no error) must be described by
/// ONE decision -- `grid2d_for` -- that the kernel text, the launch shape and
/// the pipeline cache key all follow. Each case below is a real op whose grid
/// is past `u32::MAX`, built without allocating a byte of tensor data.
mod flat_grid_form {

    use proxima_numeric::NumericPolicy;

    use super::*;

    #[cfg(any(target_os = "macos", feature = "metal-tiled-gemm"))]
    const FLAT_MARKER: &str = "ulong wide_group_index";
    #[cfg(feature = "metal")]
    const LINEAR_SIGNATURE: &str = "uint gid [[thread_position_in_grid]]";

    #[cfg(feature = "metal")]
    struct FlatCase {
        label: &'static str,
        bound: BoundOp,
        narrow: BoundOp,
        policy: NumericPolicy,
    }

    #[cfg(feature = "metal")]
    fn elementwise_tanh_op_2d(rows: u32, columns: u32) -> BoundOp {
        let mut program = Vec::new();
        let source = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(rows), Extent::Static(columns)],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Tanh,
                operands: vec![(source, IndexMap::Affine(map::projection(2, &[0, 1])))],
                name: None,
            },
        );
        let shapes = infer(&program, &[]).expect("elementwise infers");
        bind(
            &program,
            &shapes,
            &[terminal(&program)],
            NumericPolicy::default(),
        )
        .expect("elementwise lowers")
        .into_iter()
        .next()
        .expect("one bound emitted")
    }

    /// A per-layer-input projection shape: a `[features, k]` half-width
    /// weight against `[rows, k]` f32 activations. The F16 weight itself takes
    /// the tiled GEMM now (it has a `tiled_decode` description), so this fixture
    /// stands the shape with a BF16 weight, which has none and stays a
    /// cooperative reduce at the lowered `reduce_width` lanes.
    #[cfg(feature = "metal")]
    fn per_layer_projection_op(rows: u32, reduction: u32, features: u32) -> BoundOp {
        let mut program = Vec::new();
        let weights = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT16,
                shape: vec![Extent::Static(features), Extent::Static(reduction)],
                name: None,
            },
        );
        let activations = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(rows), Extent::Static(reduction)],
                name: None,
            },
        );
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: vec![
                    (weights, IndexMap::Affine(map::projection(3, &[1, 2]))),
                    (activations, IndexMap::Affine(map::projection(3, &[0, 2]))),
                ],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: product,
                in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
                out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
                keep: Keep::Reduce,
                name: Some("per_layer_model_proj".into()),
            }),
        );
        let shapes = infer(&program, &[]).expect("projection infers");
        let dense = Vec::new();
        let blocks: Vec<proxima_tensor::QuantizedBlock> = proxima_tensor::block_node_ids(&program)
            .iter()
            .map(|node| {
                if *node == weights {
                    proxima_tensor::QuantizedBlock::Packed {
                        codec: Codec::BFloat16,
                        bytes: &[],
                    }
                } else {
                    proxima_tensor::QuantizedBlock::from(dense.as_slice())
                }
            })
            .collect();
        let mut bound = proxima_tensor::bind::bind_with_leaf_formats(
            &program,
            &shapes,
            &[terminal(&program)],
            &proxima_tensor::bind::LeafFormats::from_blocks(&program, &blocks),
            NumericPolicy::default(),
        )
        .expect("projection lowers");
        lower(&mut bound, NumericPolicy::default(), &executes());
        bound.into_iter().next().expect("one fused bound emitted")
    }

    #[cfg(feature = "metal")]
    fn unpacked(
        label: &'static str,
        bound: BoundOp,
        narrow: BoundOp,
        policy: NumericPolicy,
    ) -> FlatCase {
        FlatCase {
            label,
            bound,
            narrow,
            policy,
        }
    }

    #[cfg(feature = "metal")]
    fn gated_delta_net_op(num_v_heads: u64) -> BoundOp {
        let operands = (0..6)
            .map(|index| {
                (
                    NodeId(index),
                    Layout {
                        base: 0,
                        strides: vec![1].into(),
                    },
                    None,
                    None,
                )
            })
            .collect();
        BoundOp::new(
            NodeId(6),
            DType::FLOAT32,
            vec![1, num_v_heads, 128],
            BoundOpKind::GatedDeltaNet {
                operands,
                n_tokens: 1,
                kv_heads: 1,
                num_v_heads,
                head_k_dim: 4,
                head_v_dim: 128,
                query_key_head_stride: 4,
                query_key_dim_stride: 1,
                inv_sqrt_key_dim: 0.5,
                state_out: NodeId(7),
            },
        )
    }

    #[cfg(feature = "metal")]
    fn cached_attention_with_query_vectors(query_vectors: u64) -> BoundOp {
        let mut bound = cached_attention_op_dynamic(0, 8);
        bound.extents = vec![query_vectors, 1, 1, 4];
        bound
    }

    #[cfg(feature = "metal")]
    fn position_only_op(kind: BoundOpKind, extent: u64) -> BoundOp {
        BoundOp::new(NodeId(0), DType::FLOAT32, vec![extent, extent], kind)
    }

    /// Every kernel form that can take the flat path, each as a `(wide,
    /// narrow)` pair: the same op structure at a shape past `u32::MAX` threads
    /// and at one that fits. The wide shapes only ever reach `emit` and
    /// `kernel_dispatch_shape`, so no tensor data exists for any of them.
    #[cfg(feature = "metal")]
    fn flat_cases() -> Vec<FlatCase> {
        let packed_row = packed_row_multi_token_op(1, 256, 4_000_000_000);
        let packed_narrow = packed_row_multi_token_op(1, 256, 64);
        let projection = per_layer_projection_op(1873, 1536, 8960);
        let projection_narrow = per_layer_projection_op(2, 1536, 64);
        let cases = vec![
            FlatCase {
                label: "cooperative reduce: per_layer_model_proj at 1873 rows, 256 lanes",
                bound: projection,
                narrow: projection_narrow,
                policy: NumericPolicy::bit_exact().with_reassociation(true),
            },
            unpacked(
                "serial reduce: one thread per output past u32::MAX",
                matmul_op_with_reduce(70_000, 8, 70_000, ScalarOp::Maximum),
                matmul_op_with_reduce(64, 8, 64, ScalarOp::Maximum),
                NumericPolicy::default(),
            ),
            unpacked(
                "elementwise: 70000 x 70000 elements",
                elementwise_tanh_op_2d(70_000, 70_000),
                elementwise_tanh_op_2d(8, 8),
                NumericPolicy::default(),
            ),
            unpacked(
                "iota",
                position_only_op(BoundOpKind::Iota, 70_000),
                position_only_op(BoundOpKind::Iota, 8),
                NumericPolicy::default(),
            ),
            unpacked(
                "constant",
                position_only_op(BoundOpKind::Constant { value: 1.5 }, 70_000),
                position_only_op(BoundOpKind::Constant { value: 1.5 }, 8),
                NumericPolicy::default(),
            ),
            FlatCase {
                label: "packed row-blocked Q4_K matvec with 4e9 output rows",
                bound: q4k_row(packed_row),
                narrow: q4k_row(packed_narrow),
                policy: NumericPolicy::default(),
            },
            unpacked(
                "cached attention: split kernel over 3e8 query vectors",
                cached_attention_with_query_vectors(300_000_000),
                cached_attention_with_query_vectors(1),
                NumericPolicy::default(),
            ),
            unpacked(
                "cached softmax weights: 2e8 attention rows",
                cached_softmax_weights_op(200_000_000, 1024, 64),
                cached_softmax_weights_op(8, 1024, 64),
                NumericPolicy::default(),
            ),
            unpacked(
                "gated delta net: 2^25 heads x 128 rows",
                gated_delta_net_op(1 << 25),
                gated_delta_net_op(4),
                NumericPolicy::default(),
            ),
        ];
        cases
            .into_iter()
            .map(|case| FlatCase {
                bound: lowered(&case.bound, case.policy, &EmitKnobs::default()),
                narrow: lowered(&case.narrow, case.policy, &EmitKnobs::default()),
                ..case
            })
            .collect()
    }

    #[cfg(feature = "metal")]
    #[test]
    fn every_kernel_past_the_thread_index_renders_and_dispatches_the_flat_form_together() {
        let limit = u64::from(u32::MAX);
        let cases = flat_cases();
        assert_eq!(
            cases.len(),
            9,
            "one case per kernel form that can take the flat path"
        );

        for case in &cases {
            let kernel = emit(&case.bound, case.policy)
                .unwrap_or_else(|error| panic!("{}: emit failed: {error}", case.label));
            let (_, shape) = kernel_dispatch_shape(&case.bound, case.policy, &EmitKnobs::default())
                .unwrap_or_else(|error| panic!("{}: dispatch shape failed: {error}", case.label));

            assert!(
                kernel.grid.threads > limit,
                "{}: the case must be past u32::MAX threads, got {}",
                case.label,
                kernel.grid.threads
            );
            assert_eq!(
                kernel.grid, shape,
                "{}: emit and the cache-hit dispatch shape disagree",
                case.label
            );
            let spec = shape.grid2d.unwrap_or_else(|| {
                panic!(
                    "{}: a {}-thread grid dispatched 1D",
                    case.label, shape.threads
                )
            });
            assert_eq!(
                spec.form,
                Grid2DForm::FlatThreadgroupIndex,
                "{}",
                case.label
            );

            assert!(
                kernel.source.contains(FLAT_MARKER),
                "{}: source must take threadgroup coordinates:\n{}",
                case.label,
                kernel.source
            );
            for scalar_attribute in [
                "uint tg [[",
                "uint tgid [[",
                "uint tptg [[",
                "uint local [[",
                "uint3 dense_batch_gid [[",
            ] {
                assert!(
                    !kernel.source.contains(scalar_attribute),
                    "{}: Metal rejects a scalar grid attribute beside the vector ones, but the source \
                     still declares `{scalar_attribute}`:\n{}",
                    case.label,
                    kernel.source
                );
            }
            assert!(
                !kernel.source.contains(LINEAR_SIGNATURE),
                "{}: source still indexes a 32-bit thread position:\n{}",
                case.label,
                kernel.source
            );
            assert!(
                kernel.source.contains("ulong wide_group_index = "),
                "{}: the flat threadgroup index must be rebuilt in 64 bits",
                case.label
            );

            let narrow = emit(&case.narrow, case.policy).unwrap_or_else(|error| {
                panic!("{}: narrow sibling emit failed: {error}", case.label)
            });
            assert_eq!(
                narrow.grid.grid2d, None,
                "{}: the narrow sibling must stay 1D",
                case.label
            );
            assert!(
                !narrow.source.contains(FLAT_MARKER),
                "{}: the narrow sibling must not carry the flat form",
                case.label
            );

            let width = spec.threads_per_threadgroup_x;
            assert_eq!(spec.threads_per_threadgroup_y, 1, "{}", case.label);
            assert_eq!(
                spec.threadgroups_x * spec.threadgroups_y,
                shape.threads.div_ceil(width),
                "{}: the rectangle must hold exactly the threadgroups the grid needs",
                case.label
            );
            assert!(
                spec.threadgroups_x <= crate::sized::GRID_MAX_THREADGROUPS_X,
                "{}",
                case.label
            );
            assert!(spec.threadgroups_y <= limit, "{}", case.label);
            match shape.threadgroup_width {
                Some(pinned) if shape.threads % pinned == 0 => {
                    assert_eq!(
                        width, pinned,
                        "{}: a pinned width that divides the grid is launched as-is",
                        case.label
                    );
                }
                Some(_) => assert_eq!(
                    width, SIMD_WIDTH,
                    "{}: a pinned width that does not divide the grid falls back to one simdgroup",
                    case.label
                ),
                None => assert_eq!(width, SIMD_WIDTH, "{}", case.label),
            }
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    fn the_flat_form_gets_its_own_pipeline_identity_and_the_linear_sibling_keeps_its_own() {
        for case in flat_cases() {
            let wide_key = kernel_cache_key(&case.bound, case.policy)
                .unwrap_or_else(|error| panic!("{}: cache key failed: {error}", case.label));
            let narrow_key = kernel_cache_key(&case.narrow, case.policy).unwrap_or_else(|error| {
                panic!("{}: sibling cache key failed: {error}", case.label)
            });

            assert!(wide_key.contains("_wg"), "{}: {wide_key}", case.label);
            assert!(!narrow_key.contains("_wg"), "{}: {narrow_key}", case.label);
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    fn a_grid_that_fits_a_32_bit_thread_index_keeps_the_linear_form() {
        let bound = per_layer_projection_op(1872, 1536, 8960);

        let kernel =
            emit(&bound, NumericPolicy::bit_exact().with_reassociation(true)).expect("emits");

        assert_eq!(
            kernel.grid.threads,
            1872 * 8960 * 256,
            "the last row count that fits is 4_294_082_560 threads"
        );
        assert!(kernel.grid.threads <= u64::from(u32::MAX));
        assert_eq!(kernel.grid.grid2d, None);
        assert!(kernel.source.contains(LINEAR_SIGNATURE));
        assert!(!kernel.source.contains(FLAT_MARKER));
    }

    #[cfg(feature = "metal-core")]
    #[test]
    fn a_thread_count_that_wraps_u64_is_rejected_instead_of_truncated() {
        let bound = BoundOp::new(
            NodeId(4),
            DType::FLOAT32,
            vec![u64::from(u32::MAX), u64::from(u32::MAX), 8],
            BoundOpKind::Iota,
        );

        let overflow =
            kernel_dispatch_shape(&bound, NumericPolicy::default(), &EmitKnobs::default());

        assert!(
            matches!(
                overflow,
                Err(EmitError::GridExceedsThreadIndex { node, threads: u64::MAX, .. }) if node == NodeId(4)
            ),
            "(2^32-1)^2 * 8 threads is 1.5e20, past u64::MAX: {overflow:?}"
        );
    }

    #[cfg(feature = "metal-core")]
    #[test]
    fn a_grid_with_more_threadgroups_than_two_axes_can_hold_is_rejected() {
        let bound = BoundOp::new(
            NodeId(4),
            DType::FLOAT32,
            vec![u64::from(u32::MAX), u64::from(u32::MAX)],
            BoundOpKind::Iota,
        );

        let rejected =
            kernel_dispatch_shape(&bound, NumericPolicy::default(), &EmitKnobs::default());

        assert!(
            matches!(rejected, Err(EmitError::GridExceedsThreadIndex { .. })),
            "(2^32-1)^2 threads is 5.8e17 threadgroups of 32, and their largest divisor under \
             {} leaves y above u32::MAX: {rejected:?}",
            crate::sized::GRID_MAX_THREADGROUPS_X
        );
    }

    #[test]
    fn a_threadgroup_count_with_no_divisor_to_spill_into_y_is_rejected() {
        let prime_groups = 4_294_967_311u64;

        let rejected = flat_grid2d(NodeId(3), prime_groups * SIMD_WIDTH, None, false);

        assert!(
            matches!(
                rejected,
                Err(EmitError::GridExceedsThreadIndex { node, limit, .. })
                    if node == NodeId(3) && limit == u64::from(u32::MAX) * SIMD_WIDTH
            ),
            "a prime group count above u32::MAX cannot be split: {rejected:?}"
        );
    }

    #[test]
    fn a_composite_threadgroup_count_above_u32_max_splits_across_both_axes() {
        let composite_groups = 3 * 1_431_655_771u64;

        let spec = flat_grid2d(NodeId(3), composite_groups * SIMD_WIDTH, None, false)
            .expect("3 * 1431655771 threadgroups split as 3 x 1431655771");

        assert_eq!(spec.threadgroups_x * spec.threadgroups_y, composite_groups);
        assert!(spec.threadgroups_y <= u64::from(u32::MAX));
    }

    #[test]
    fn the_rectangle_never_launches_a_threadgroup_the_grid_does_not_need() {
        let spec = flat_grid2d(NodeId(17), 1873 * 8960 * 256, Some(256), false)
            .expect("node 17 at 1873 rows");

        assert_eq!(spec.threadgroups_x * spec.threadgroups_y, 1873 * 8960);
        assert!(spec.threadgroups_x <= crate::sized::GRID_MAX_THREADGROUPS_X);
        assert_eq!(spec.threads_per_threadgroup_x, 256);
    }

    #[test]
    fn a_pinned_threadgroup_width_that_does_not_divide_the_grid_launches_one_simdgroup_wide() {
        let threads = SIMD_WIDTH * 4_000_000_001;

        let spec = flat_grid2d(NodeId(5), threads, Some(64), true)
            .expect("an odd number of simdgroups still launches");

        assert_eq!(spec.threads_per_threadgroup_x, SIMD_WIDTH);
        assert_eq!(
            spec.threadgroups_x * spec.threadgroups_y,
            threads.div_ceil(SIMD_WIDTH)
        );
    }

    #[cfg(feature = "metal")]
    #[test]
    fn expert_source_substitution_refuses_the_flat_form() {
        let projection = per_layer_projection_op(1873, 1536, 8960);
        let weight_node = projection.operands()[0].0;
        let policy = NumericPolicy::bit_exact().with_reassociation(true);
        let bound = expert_source_described(
            &projection,
            weight_node,
            None,
            policy,
            &EmitKnobs::default(),
        );
        assert_eq!(
            bound.cooperative_dispatch,
            Some(true),
            "a mixed expert source lowers the cooperative reduce marker, the pairing production makes with expert_source_mode"
        );

        let codecs = bound.operand_formats().collect::<Vec<_>>();
        let threads = grid_threads(&bound, &codecs, policy, &EmitKnobs::default())
            .expect("threads");

        let refused = grid2d_for(
            &bound,
            &codecs,
            policy,
            true,
            threads,
            AttentionRowSchedule::legacy(),
            &EmitKnobs::default(),
        );

        assert!(
            matches!(refused, Err(EmitError::WideGridUnsupported { .. })),
            "{refused:?}"
        );
    }

    #[cfg(feature = "metal-moe-mul-mat-id")]
    #[test]
    fn a_round_batched_reduce_past_the_thread_index_reads_its_round_from_the_flat_group_z() {
        let mut bound = round_batched_matmul_op(3);
        bound.extents[0] = 20_000_000;
        bound.extents[1] = 1_000;

        let kernel = emit(&bound, NumericPolicy::default()).expect("emits");

        assert_eq!(
            kernel.grid.grid2d.map(|spec| spec.form),
            Some(Grid2DForm::FlatThreadgroupIndex)
        );
        assert_eq!(kernel.grid.depth, 3, "the round axis stays the z extent");
        assert!(
            kernel.source.contains("round_table[wide_group.z]"),
            "{}",
            kernel.source
        );
        assert!(!kernel.source.contains("round_gid"), "{}", kernel.source);
        assert!(kernel.source.contains("ulong gid = "));
    }

    #[cfg(feature = "metal-tiled-gemm")]
    #[test]
    fn the_tiled_gemm_one_d_form_past_the_thread_index_takes_the_flat_form() {
        let wide = tiled_gemm_op(300_000, 1536, 4_000_000);
        let narrow = tiled_gemm_op(510, 1536, 128);
        let weight = wide.operands()[0].0;
        let [wide, narrow] = [wide, narrow].map(|op| reading_packed(op, weight, Codec::Q4_0));

        let knobs = EmitKnobs::default().with_tiled_gemm_grid2d(false);
        {
            let kernel =
                emit_with_knobs(&wide, NumericPolicy::default(), &knobs).expect("wide tiled emits");
            let sibling = emit_with_knobs(&narrow, NumericPolicy::default(), &knobs)
                .expect("narrow tiled emits");

            assert!(kernel.grid.threads > u64::from(u32::MAX));
            let spec = kernel
                .grid
                .grid2d
                .expect("a tiled grid past u32::MAX threads cannot dispatch 1D");
            assert_eq!(spec.form, Grid2DForm::FlatThreadgroupIndex);
            assert_eq!(
                spec.threads_per_threadgroup_x,
                (TILED_GEMM_NSG as u64) * SIMD_WIDTH
            );
            assert_eq!(
                spec.threadgroups_x * spec.threadgroups_y * spec.threads_per_threadgroup_x,
                kernel.grid.threads
            );
            assert!(kernel.source.contains(FLAT_MARKER), "{}", kernel.source);
            assert!(
                !kernel.source.contains(LINEAR_SIGNATURE),
                "{}",
                kernel.source
            );
            assert_eq!(sibling.grid.grid2d, None);
            assert!(!sibling.source.contains(FLAT_MARKER));
        }
    }

    #[cfg(feature = "metal-tiled-gemm")]
    #[test]
    fn the_tile_coordinate_form_needs_no_widening_however_wide_the_grid() {
        let wide = tiled_gemm_op(300_000, 1536, 4_000_000);
        let weight = wide.operands()[0].0;
        let wide = reading_packed(wide, weight, Codec::Q4_0);

        let knobs = EmitKnobs::default().with_tiled_gemm_grid2d(true);
        {
            let kernel =
                emit_with_knobs(&wide, NumericPolicy::default(), &knobs).expect("wide tiled emits");

            assert!(kernel.grid.threads > u64::from(u32::MAX));
            let spec = kernel
                .grid
                .grid2d
                .expect("the lever dispatches threadgroup coordinates");
            assert_eq!(spec.form, Grid2DForm::TileCoordinates);
            assert!(!kernel.source.contains(FLAT_MARKER), "{}", kernel.source);
        }
    }

    #[cfg(feature = "metal-tiled-gemm")]
    #[test]
    fn the_dense_batched_gemm_one_d_form_past_the_thread_index_reads_its_batch_from_the_flat_group_z()
     {
        let bound = dense_batched_score_shaped_op(2_000_000, 2_000_000, 8, 128);

        let knobs = EmitKnobs::default().with_tiled_gemm_grid2d(false);
        {
            let kernel = emit_with_knobs(&bound, NumericPolicy::llama_relaxed(), &knobs)
                .expect("dense batched emits");

            assert!(kernel.grid.threads > u64::from(u32::MAX));
            assert_eq!(kernel.grid.depth, 8, "the batch axis stays the z extent");
            assert_eq!(
                kernel.grid.grid2d.map(|spec| spec.form),
                Some(Grid2DForm::FlatThreadgroupIndex)
            );
            assert!(
                kernel.source.contains("(long)wide_group.z"),
                "{}",
                kernel.source
            );
            assert!(
                !kernel.source.contains("dense_batch_gid"),
                "{}",
                kernel.source
            );
            assert!(kernel.source.contains(FLAT_MARKER));
        }
    }

    #[cfg(feature = "metal-tiled-gemm")]
    #[test]
    fn a_batched_launch_whose_slice_fits_but_whose_whole_grid_does_not_takes_the_flat_form() {
        let bound = dense_batched_score_shaped_op(102_400, 200_000, 8, 128);
        let knobs = EmitKnobs::default().with_tiled_gemm_grid2d(false);

        {
            let kernel =
                emit_with_knobs(&bound, NumericPolicy::llama_relaxed(), &knobs).expect("emits");

            assert!(
                kernel.grid.threads <= u64::from(u32::MAX),
                "one z slice fits: {}",
                kernel.grid.threads
            );
            assert_eq!(kernel.grid.depth, 8);
            assert!(kernel.grid.threads * kernel.grid.depth > u64::from(u32::MAX));
            assert_eq!(
                kernel.grid.grid2d.map(|spec| spec.form),
                Some(Grid2DForm::FlatThreadgroupIndex),
                "the launch covers threads x depth, and that product is what a 32-bit width cannot hold"
            );
            assert!(kernel.source.contains(FLAT_MARKER));
        }
    }

    #[test]
    fn a_pinned_width_that_does_not_divide_the_grid_is_refused_for_a_kernel_that_reads_it() {
        let refused = flat_grid2d(NodeId(5), SIMD_WIDTH * 4_000_000_001, Some(64), false);

        assert!(
            matches!(refused, Err(EmitError::WideGridUnsupported { node, .. }) if node == NodeId(5)),
            "{refused:?}"
        );
    }

    #[test]
    fn cached_attention_with_grouped_queries_is_refused_when_its_width_does_not_divide_the_grid() {
        let mut bound = cached_attention_op_dynamic(0, 1_000_000);
        bound.extents = vec![300_000_001, 1, 1, 4];
        let BoundOpKind::CachedAttention { query_groups, .. } = &mut bound.kind else {
            unreachable!("cached_attention_op_dynamic builds a CachedAttention")
        };
        *query_groups = 3;

        let refused = emit(&bound, NumericPolicy::default());

        assert!(
            matches!(refused, Err(EmitError::WideGridUnsupported { .. })),
            "three query groups share one threadgroup, so a grid that is not a whole number of them \
             cannot fall back to 32 lanes: {:?}",
            refused.as_ref().map(|kernel| kernel.grid)
        );
    }

    #[test]
    fn a_flat_launch_is_re_cut_for_a_pipeline_that_cannot_run_the_pinned_width() {
        let spec = flat_grid2d(NodeId(17), 1873 * 8960 * 256, Some(256), false)
            .expect("node 17 at 1873 rows");

        let fitted = fit_flat_width(spec, 128);

        assert_eq!(fitted.threads_per_threadgroup_x, 128);
        assert_eq!(
            fitted.threadgroups_x * fitted.threadgroups_y * fitted.threads_per_threadgroup_x,
            1873 * 8960 * 256,
            "halving the width doubles the threadgroups and launches the same threads"
        );
        assert!(fitted.threadgroups_x <= crate::sized::GRID_MAX_THREADGROUPS_X);
        assert_eq!(
            fit_flat_width(spec, 256),
            spec,
            "a width the pipeline allows is left alone"
        );
        assert_eq!(fit_flat_width(spec, 1024), spec);
    }

    #[cfg(feature = "metal-tiled-gemm")]
    #[test]
    fn the_tile_coordinate_launch_is_never_re_cut_for_a_pipeline_width() {
        let tiles = Grid2DSpec {
            form: Grid2DForm::TileCoordinates,
            threadgroups_x: 47,
            threadgroups_y: 140,
            threads_per_threadgroup_x: SIMD_WIDTH,
            threads_per_threadgroup_y: TILED_GEMM_NSG as u64,
            threadgroup_bytes: 0,
        };

        assert_eq!(fit_flat_width(tiles, 64), tiles);
    }

    /// Offline compile with the real Metal toolchain (`xcrun metal -c`, no
    /// device); a missing toolchain fails the test, never skips it.
    #[cfg(target_os = "macos")]
    fn assert_compiles_with_the_metal_toolchain(label: &str, source: &str) {
        let directory = tempfile::tempdir().expect("tempdir creation must not fail in ci");
        let metal_path = directory.path().join("kernel.metal");
        std::fs::write(&metal_path, source).expect("write metal source to a temp file");
        let output = std::process::Command::new("xcrun")
            .args(["-sdk", "macosx", "metal", "-c"])
            .arg(&metal_path)
            .arg("-o")
            .arg(directory.path().join("kernel.air"))
            .output()
            .unwrap_or_else(|error| {
                panic!("metal toolchain unavailable ({error}) -- a red gate, not a skip")
            });
        assert!(
            output.status.success(),
            "{label}: metal compile failed:\n--- source ---\n{source}\n--- stderr ---\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_cached_attention_merge_kernel_past_the_thread_index_takes_the_flat_form_and_compiles() {
        let mut bound = cached_attention_op_dynamic(0, 1_000_000);
        bound.extents = vec![300_000_000, 1, 1, 8];
        let BoundOpKind::CachedAttention {
            head_dim,
            rotary_dim,
            ..
        } = &mut bound.kind
        else {
            unreachable!("cached_attention_op_dynamic builds a CachedAttention")
        };
        *head_dim = 8;
        *rotary_dim = 8;

        let merge = emit_cached_attention_merge(&bound, NumericPolicy::llama_relaxed())
            .expect("emits")
            .expect("a long context under the relaxed policy needs the merge dispatch");

        assert!(
            merge.grid.threads > u64::from(u32::MAX),
            "{}",
            merge.grid.threads
        );
        assert_eq!(
            merge.grid.grid2d.map(|spec| spec.form),
            Some(Grid2DForm::FlatThreadgroupIndex)
        );
        assert!(merge.source.contains(FLAT_MARKER), "{}", merge.source);
        assert_compiles_with_the_metal_toolchain("cached attention merge", &merge.source);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cached_attention_with_grouped_queries_past_the_thread_index_launches_its_pinned_width_and_compiles()
     {
        let mut bound = cached_attention_op_dynamic(0, 1_000_000);
        bound.extents = vec![300_000_000, 1, 1, 4];
        let BoundOpKind::CachedAttention { query_groups, .. } = &mut bound.kind else {
            unreachable!("cached_attention_op_dynamic builds a CachedAttention")
        };
        *query_groups = 4;

        let kernel = emit(&bound, NumericPolicy::default()).expect("emits");
        let spec = kernel
            .grid
            .grid2d
            .expect("a grid past u32::MAX cannot dispatch 1D");

        assert_eq!(
            Some(spec.threads_per_threadgroup_x),
            kernel.grid.threadgroup_width,
            "pinned width is launched as pinned"
        );
        assert!(
            spec.threads_per_threadgroup_x > SIMD_WIDTH,
            "the four query groups share one threadgroup"
        );
        assert_compiles_with_the_metal_toolchain(
            "cached attention, query_groups=4",
            &kernel.source,
        );
    }

    #[cfg(all(target_os = "macos", feature = "metal-moe-mul-mat-id"))]
    #[test]
    fn a_round_batched_reduce_past_the_thread_index_compiles() {
        let mut bound = round_batched_matmul_op(3);
        bound.extents[0] = 20_000_000;
        bound.extents[1] = 1_000;

        let kernel = emit(&bound, NumericPolicy::default()).expect("emits");

        assert_compiles_with_the_metal_toolchain("round-batched reduce", &kernel.source);
    }

    #[cfg(all(target_os = "macos", feature = "metal-moe-mul-mat-id"))]
    #[test]
    fn a_round_batched_reduce_within_the_thread_index_compiles() {
        let bound = round_batched_matmul_op(3);

        let kernel = emit(&bound, NumericPolicy::default()).expect("emits");

        assert_compiles_with_the_metal_toolchain(
            "round-batched reduce, scalar gid",
            &kernel.source,
        );
    }
}

/// What one encode of a decode-shaped op costs in heap allocations, counted
/// over the cache-key and dispatch-shape pair every `resolve_steps` and cold
/// `encode_op` performs. The counted budget for each op is what the same pair
/// allocated on `73fd1cbd` (main, before the grid decision existed), measured
/// by running this module against that commit with the pair spelled
/// `kernel_cache_key` then `kernel_dispatch_shape`; the tip must not exceed it.
/// `proxima_test::alloc_count` installs the counting allocator for this test
/// binary only under the `alloc-count` feature, and nextest gives each test its
/// own process, so no other test shares the counter.
#[cfg(feature = "alloc-count")]
mod encode_allocation_budget {
    use proxima_test::alloc_count::{CountingAllocator, allocations, reset};

    use super::*;

    #[global_allocator]
    static ALLOCATOR: CountingAllocator = CountingAllocator;

    struct EncodeCase {
        label: &'static str,
        bound: BoundOp,
        base_allocations: usize,
    }

    fn packed_weight(bound: BoundOp, codec: Codec) -> BoundOp {
        let weight = bound.operands()[0].0;
        reading_packed(bound, weight, codec)
    }

    fn encode_cases() -> Vec<EncodeCase> {
        let q4k_matvec = packed_row_multi_token_op(1, 1536, 8960);
        let q6k_matvec = packed_row_multi_token_op(1, 4096, 2048);
        let tiled = tiled_gemm_op(64, 256, 128);
        vec![
            EncodeCase {
                label: "q4k_matvec_decode",
                bound: packed_weight(q4k_matvec, Codec::Q4K),
                base_allocations: BASE_Q4K_MATVEC,
            },
            EncodeCase {
                label: "q6k_matvec_decode",
                bound: packed_weight(q6k_matvec, Codec::Q6K),
                base_allocations: BASE_Q6K_MATVEC,
            },
            EncodeCase {
                label: "tiled_gemm_prefill",
                bound: packed_weight(tiled, Codec::Q4K),
                base_allocations: BASE_TILED_GEMM,
            },
            EncodeCase {
                label: "f32_matmul",
                bound: matmul_op(1, 256, 5),
                base_allocations: BASE_F32_MATMUL,
            },
            EncodeCase {
                label: "elementwise_tanh",
                bound: elementwise_tanh_op(4096),
                base_allocations: BASE_ELEMENTWISE,
            },
            EncodeCase {
                label: "cached_attention",
                bound: cached_attention_op_dynamic(64, 1),
                base_allocations: BASE_CACHED_ATTENTION,
            },
            EncodeCase {
                label: "cached_softmax_weights",
                bound: cached_softmax_weights_op(4, 64, 64),
                base_allocations: BASE_CACHED_SOFTMAX,
            },
        ]
    }

    const BASE_Q4K_MATVEC: usize = 297;
    const BASE_Q6K_MATVEC: usize = 258;
    const BASE_TILED_GEMM: usize = 254;
    const BASE_F32_MATMUL: usize = 179;
    const BASE_ELEMENTWISE: usize = 14;
    const BASE_CACHED_ATTENTION: usize = 13;
    const BASE_CACHED_SOFTMAX: usize = 9;

    fn encode_pair(case: &EncodeCase) -> usize {
        let policy = NumericPolicy::default();
        let before = allocations();
        let (_, grid) = kernel_dispatch_shape(&case.bound, policy, &EmitKnobs::default())
            .expect("the fixture's grid is describable");
        let key = kernel_cache_key_for_grid(&case.bound, policy, &EmitKnobs::default(), &grid)
            .expect("the fixture has a cache key");
        let count = allocations() - before;
        core::hint::black_box(key);
        count
    }

    #[test]
    fn encoding_a_decode_op_allocates_no_more_than_it_did_before_the_grid_decision() {
        let mut over_budget = Vec::new();
        for case in encode_cases() {
            encode_pair(&case);
            reset();
            let measured = encode_pair(&case);
            eprintln!(
                "encode_allocations label={} measured={measured}",
                case.label
            );
            if measured > case.base_allocations {
                over_budget.push((case.label, measured, case.base_allocations));
            }
        }

        assert!(
            over_budget.is_empty(),
            "(label, measured, base) over budget: {over_budget:?}"
        );
    }
}

/// The merge splice widens a kernel's scalar `uint gid [[thread_position_in_grid]]`
/// into a `uint3` and reads the member index off its `z`. A kernel in the
/// tile-coordinate form has no scalar `gid` at all (it declares
/// `[[threadgroup_position_in_grid]]` instead), so the splice cannot apply to
/// it: `build_merged_dispatch` declines a leader with `grid2d` set rather than
/// let this error fail plan resolution. Merging tile-form kernels would need a
/// splice over threadgroup coordinates, which changes kernel text and needs a
/// device to check, so it stays a separate measured change.
#[cfg(all(feature = "metal-horizontal-merge", feature = "metal-tiled-gemm"))]
#[test]
fn the_merge_splice_has_no_scalar_gid_to_widen_in_a_tile_form_kernel() {
    let bound = tiled_gemm_op(510, 1536, 128);
    let weight = bound.operands()[0].0;
    let bound = reading_packed(bound, weight, Codec::Q4_0);

    let knobs = EmitKnobs::default().with_tiled_gemm_grid2d(true);
    {
        let mut kernel =
            emit_with_knobs(&bound, NumericPolicy::default(), &knobs).expect("tiled emits");
        assert_eq!(
            kernel.grid.grid2d.map(|spec| spec.form),
            Some(Grid2DForm::TileCoordinates),
            "the lever must put this fixture in the tile form for the test to mean anything"
        );

        let outcome = splice_horizontal_merge_base_table(
            &mut kernel,
            bound.node,
            0,
            "uchar",
            1,
            "float",
            "float",
        );

        assert!(
            matches!(
                outcome,
                Err(EmitError::RenderKindMismatch {
                    expected: "scalar thread_position_in_grid parameter",
                    ..
                })
            ),
            "{outcome:?}"
        );
    }
}

#[test]
fn lowered_activation_rows_are_the_smallest_power_of_two_holding_the_tokens_up_to_the_group() {
    let group = u64::from(
        executes()
            .activation_rows_per_fold
            .expect("metal facts state the activation rows per fold"),
    );
    let cases: [(u64, u64); 9] = [
        (0, 1),
        (1, 1),
        (2, 2),
        (3, 4),
        (4, 4),
        (5, 8),
        (8, 8),
        (9, 8),
        (27, 8),
    ];

    for (token_total, expected_cap) in cases {
        assert_eq!(
            u64::from(crate::lowering::activation_rows_for(
                token_total,
                group as u32
            )),
            expected_cap.min(group),
            "token_total {token_total} must fold {expected_cap} rows per streamed weight row \
             (bounded by the group {group})"
        );
    }
}

/// The tied LM head is a `Q6_K` matmul, and a token group must not fall back
/// to the per-element arm: that arm re-derives `d`, `ql`, `qh` and the scale
/// byte for every element of every token (`q6k_element`), which cost the
/// gemma4-E2B head 8.58 ms at width 2 against 1.17 ms at width 1. The fast arm
/// decodes a lane's 16 levels once per super-block (`level0..level3`) and
/// reads no per-element helper.
#[cfg(feature = "metal")]
#[test]
fn q6k_multi_row_kernel_decodes_each_super_block_once_for_the_token_group() {
    let rows = crate::sized::PACKED_ROWS_PER_GROUP_Q6K;
    let cases: [(u32, &str, usize); 4] =
        [(2, "_ac2", 2), (3, "_ac4", 4), (4, "_ac4", 4), (5, "", 8)];

    for (tokens, cap_suffix, accumulator_cap) in cases {
        let accumulator_decl = format!("float sumf[{accumulator_cap}][{rows}];");
        let bound = packed_row_multi_token_op(tokens, 1536, 1024);
        let weight_node = bound.operands()[0].0;
        let bound = reading_packed(bound, weight_node, Codec::Q6K);

        let knobs = EmitKnobs::default();
        let key = kernel_cache_key_with_knobs(&bound, NumericPolicy::default(), &knobs)
            .expect("q6k multi-row cache key");
        let source = emit_with_knobs(&bound, NumericPolicy::default(), &knobs)
            .expect("q6k multi-row emits")
            .source;
        let name = format!("multi_row_tokens{tokens}");
        let path = format!(
            "{}/src/msl_reduce_golden/{name}.msl",
            env!("CARGO_MANIFEST_DIR")
        );
        crate::reduce_golden_cases_tests::assert_golden(
            "PROXIMA_WRITE_MSL_REDUCE_GOLDEN",
            &path,
            &name,
            &source,
        );

        assert!(
            source.contains("level0[i] = (float)((int)((((uint)low_codes[i + 0u] >> 0u) & 0xfu) | ((((uint)high_codes[i + 0u] >> 0u) & 0x3u) << 4u)) - 32);")
                && source.contains(&format!("for (int s = 0; s < {accumulator_cap}; ++s)"))
                && source.contains("sumf[s][q] = sumf[s][q] + dall * (sums0 * (float)(char)scales[0u]"),
            "{tokens} tokens must decode the lane's levels once per super-block from the layout and fold the {accumulator_cap}-token group against them"
        );
        assert!(
            !source.contains("q6k_element(in") && !source.contains("q6k_element(wblk0"),
            "{tokens} tokens must not read the weight through the per-element decode"
        );
        assert!(
            source.contains(&accumulator_decl),
            "{tokens} tokens must declare {accumulator_decl}"
        );
        assert!(
            key.contains(cap_suffix),
            "{tokens} tokens: {key} lacks {cap_suffix:?}"
        );
        assert!(
            !key.contains("_u") && !key.contains("_i32"),
            "{tokens} tokens: {key} carries an unroll/index32 token the fast arm never renders"
        );
    }
}

/// gemma4-E2B's verify forward at width 2 arrives as a 2-token `Q4_0` matmul:
/// the kernel must fold exactly 2 activation rows (not the full group's 8),
/// carry that cap in its identity so a 4-token op never reuses it, and tile
/// the grid by that same cap. Token counts needing the full group keep
/// today's key. Stays below 8 tokens: with `metal-tiled-gemm` compiled in,
/// 8 and up belong to the tiled kernel, not this body.
#[cfg(feature = "metal-core")]
#[test]
fn multi_row_kernel_folds_only_the_activation_rows_the_op_has() {
    let cases: [(u32, Option<&str>, &str, u64); 4] = [
        (2, Some("_ac2"), "float sumf[2][4];", 1),
        (3, Some("_ac4"), "float sumf[4][4];", 1),
        (4, Some("_ac4"), "float sumf[4][4];", 1),
        (5, None, "float sumf[8][4];", 1),
    ];

    for (tokens, cap_suffix, accumulator_decl, token_groups) in cases {
        let bound = packed_row_multi_token_op(tokens, 256, 256);
        let weight_node = bound.operands()[0].0;
        let bound = reading_packed(bound, weight_node, Codec::Q4_0);

        let (key, source, (_, grid)) = key_source_dispatch(&bound, &EmitKnobs::default());
        let threads = grid.threads;

        match cap_suffix {
            Some(suffix) => assert!(
                key.contains(suffix),
                "{tokens} tokens: {key} lacks {suffix}"
            ),
            None => assert!(
                !key.contains("_ac"),
                "{tokens} tokens: {key} must carry no cap"
            ),
        }
        assert!(
            source.contains(accumulator_decl),
            "{tokens} tokens must declare {accumulator_decl}"
        );
        let feature_simdgroups = 256 / 4;
        assert_eq!(
            threads,
            feature_simdgroups * token_groups * 32,
            "{tokens} tokens must dispatch {token_groups} token group(s) of {feature_simdgroups} \
             single-simdgroup threadgroups"
        );
    }
}

fn top_fraction_select_op(rows: u64, has_keep_rows: bool) -> BoundOp {
    let vector = || Layout {
        base: 0,
        strides: vec![1_i64].into(),
    };
    let scalar = || Layout {
        base: 0,
        strides: Vec::<i64>::new().into(),
    };
    let mut operands = vec![
        (NodeId(0), vector(), None, None),
        (NodeId(1), scalar(), None, None),
    ];
    if has_keep_rows {
        operands.push((NodeId(2), vector(), None, None));
    }
    BoundOp::new(
        NodeId(9),
        DType::FLOAT32,
        vec![rows],
        BoundOpKind::TopFractionSelect {
            operands,
            rows,
            has_keep_rows,
        },
    )
}

#[test]
fn rank_select_entry_and_grid_follow_rows_and_keep_flag() {
    let policy = NumericPolicy::default();
    let plain = top_fraction_select_op(12, false);
    let unioned = top_fraction_select_op(12, true);
    assert_eq!(
        entry_name(&plain, policy),
        "omega_top_fraction_select_r12_k0"
    );
    assert_eq!(
        entry_name(&unioned, policy),
        "omega_top_fraction_select_r12_k1"
    );
    let knobs = EmitKnobs::default();
    assert!(
        grid_threads(&plain, &[], policy, &knobs).is_err(),
        "an op lower never scheduled has no selection width"
    );
    let scheduled = lowered(&plain, policy, &knobs);
    assert_eq!(
        grid_threads(&scheduled, &[], policy, &knobs).expect("grid resolves"),
        1024
    );
}

#[test]
fn rank_select_render_emits_kernel_entry_bindings_and_grid() {
    let policy = NumericPolicy::default();
    let kernel = emit(&top_fraction_select_op(12, false), policy).expect("selection kernel emits");
    assert_eq!(kernel.entry, "omega_top_fraction_select_r12_k0");
    assert_eq!(kernel.bindings.len(), 4);
    assert_eq!(kernel.grid.threads, 1024);
}

#[test]
fn rank_select_render_declares_four_passes() {
    let policy = NumericPolicy::default();
    let kernel = emit(&top_fraction_select_op(12, false), policy).expect("selection kernel emits");
    assert!(kernel.source.contains("constexpr uint ROWS = 12u"));
    assert_eq!(
        kernel.source.matches("simd_prefix_exclusive_sum").count(),
        1
    );
    assert_eq!(
        kernel
            .source
            .matches("atomic_fetch_add_explicit(&histogram")
            .count(),
        4
    );
    assert!(!kernel.source.contains("keep_rows"));
    let unioned = emit(&top_fraction_select_op(12, true), policy).expect("union kernel emits");
    assert!(
        unioned
            .source
            .contains("device const float* keep_rows [[buffer(2)]]")
    );
    assert!(unioned.source.contains("device float* out [[buffer(3)]]"));
}

const TOP_FRACTION_GOLDEN_CASES: [(u64, bool); 3] = [(12, false), (12, true), (5000, true)];

fn top_fraction_golden_path(rows: u64, has_keep_rows: bool) -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/top_fraction_select")
        .join(format!("r{rows}_k{}.msl", u8::from(has_keep_rows)))
}

#[test]
fn rank_select_kernel_text_matches_the_recorded_golden() {
    let policy = NumericPolicy::default();
    for (rows, has_keep_rows) in TOP_FRACTION_GOLDEN_CASES {
        let kernel = emit(&top_fraction_select_op(rows, has_keep_rows), policy)
            .expect("selection kernel emits");
        let path = top_fraction_golden_path(rows, has_keep_rows);
        let golden = std::fs::read_to_string(&path).expect("golden is recorded");
        assert_eq!(kernel.source, golden, "{}", path.display());
    }
}

#[cfg(feature = "metal-grouped-gemm")]
mod expert_grouped_gemm {
    use super::*;

    const TOKENS: u32 = 300;
    const EXPERTS: u32 = 8;
    const ROWS: u32 = 192;
    const REDUCTION: u32 = 512;
    const OUTPUT_AXES: [u16; 2] = [0, 1];
    /// The most routed rows that still leave each of the experts under the grouped minimum:
    /// the minimum counts expected tokens per expert, so it scales with the expert count.
    const BELOW_GROUPED_ROWS: u32 = (crate::sized::GROUPED_GEMM_MIN_TOKENS as u32 - 1) * EXPERTS;

    fn gathered_q8_0(tokens: u32) -> BoundOp {
        let bound = gathered_matmul_op(tokens, EXPERTS, ROWS, REDUCTION);
        let weight_node = bound.operands()[0].0;
        reading_packed_lowered(bound, weight_node, Codec::Q8_0)
    }

    fn classify(bound: &BoundOp) -> Result<TiledGemmBlock, TiledGemmRejection> {
        tiled_block_with_reason(
            bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &OUTPUT_AXES,
            &EmitKnobs::default(),
        )
    }

    #[test]
    fn a_q8_0_expert_gather_at_prefill_width_is_admitted_as_expert_grouped() {
        let bound = gathered_q8_0(TOKENS);

        let block = classify(&bound).expect("gathered q8_0 at prefill width admits");

        assert_eq!(
            block.gathered,
            Some(ExpertGather {
                slot: 0,
                route_flat: true,
                compacted: crate::sized::GROUPED_GEMM_ROUTE_COMPACTED
            })
        );
        assert_eq!(block.token_axes, vec![0]);
        assert_eq!(block.feature_axes, vec![1]);
        assert_eq!(block.codec, Codec::Q8_0);
    }

    #[test]
    fn expert_grouped_dispatch_launches_the_grid_its_route_mode_names() {
        let bound = gathered_q8_0(TOKENS);

        let kernel = emit(&bound, NumericPolicy::default()).expect("grouped kernel emits");

        let row_tiles = u64::from(ROWS).div_ceil(GROUPED_TILE_ROWS);
        let (depth, token_tiles) = if crate::sized::GROUPED_GEMM_ROUTE_COMPACTED {
            (
                1,
                u64::from(TOKENS).div_ceil(GROUPED_TILE_TOKENS) + u64::from(EXPERTS),
            )
        } else {
            (
                u64::from(EXPERTS),
                crate::sized::GROUPED_GEMM_ROUTE_SEGMENTS,
            )
        };
        assert_eq!(kernel.grid.depth, depth);
        assert_eq!(kernel.grid.threads, row_tiles * token_tiles * 128);
        assert_eq!(kernel.grid.threadgroup_width, Some(128));
        assert!(kernel.grid.grid2d.is_none());
    }

    #[test]
    fn the_rendered_kernel_ranks_tokens_by_prefix_sum_and_reports_a_bad_route() {
        let bound = gathered_q8_0(TOKENS);

        let source = emit_with_knobs(
            &bound,
            NumericPolicy::default(),
            &EmitKnobs::default().with_coord_index32(false),
        )
        .expect("grouped kernel emits")
        .source;

        assert!(
            source.contains("uint3 grouped_gid [[thread_position_in_grid]]"),
            "{source}"
        );
        assert!(
            source.contains("atomic_fetch_max_explicit(&fault[0]"),
            "{source}"
        );
        assert!(
            source.contains("grouped_expert * u.gather_element_stride[0]"),
            "{source}"
        );
        if crate::sized::GROUPED_GEMM_ROUTE_COMPACTED {
            assert!(
                source.contains("simd_prefix_exclusive_sum(hit)"),
                "{source}"
            );
            assert!(source.contains("= (uint)entry_token; }"), "{source}");
        } else {
            assert!(
                source.contains("simd_prefix_exclusive_sum(own_count)"),
                "{source}"
            );
            assert!(
                source.contains("tile_token[write_at] = (int)(own_base + entry)"),
                "{source}"
            );
        }
    }

    fn emitted_source(rows: u32) -> String {
        let bound = gathered_matmul_op(TOKENS, EXPERTS, rows, REDUCTION);
        let bound = reading_packed(bound.clone(), bound.operands()[0].0, Codec::Q8_0);
        emit_with_knobs(
            &bound,
            NumericPolicy::bit_exact().with_input_rounding(true),
            &EmitKnobs::default().with_coord_index32(false),
        )
        .expect("grouped kernel emits")
        .source
    }

    /// An op with more row tiles than `GROUPED_GEMM_COMPACTED_MAX_ROW_TILES`
    /// takes the segment scan whatever the build's route mode, so the scan
    /// kernel is reachable under any `route_mode`.
    fn scan_route_rows() -> u32 {
        let tiles = crate::sized::GROUPED_GEMM_COMPACTED_MAX_ROW_TILES + 1;
        (tiles * GROUPED_TILE_ROWS) as u32
    }

    #[test]
    fn the_scan_kernel_holds_a_tile_plus_one_whole_scan_step_of_pending_tokens() {
        let source = emitted_source(scan_route_rows());
        let step_entries = 128 * crate::sized::GROUPED_GEMM_SCAN_AHEAD;

        let capacity = format!("threadgroup int tile_token[{}];", 32 + step_entries);
        assert!(
            source.contains(&capacity),
            "{capacity} missing from {source}"
        );
        assert!(
            source.contains("threadgroup uint scan_counts[4];"),
            "{source}"
        );
        assert!(
            source.contains(&format!(
                "scan_base += 128l * {}l;",
                crate::sized::GROUPED_GEMM_SCAN_AHEAD
            )),
            "{source}"
        );
        assert!(
            source.contains("long a_tok = (long)tile_token[min(a_row, (long)tile_count - 1)];",),
            "{source}"
        );
        assert!(
            source.contains("long o_tok = (long)tile_token[j];"),
            "{source}"
        );
    }

    #[test]
    fn the_compacted_kernel_declares_only_tg_shared_and_reads_ids_from_the_device_tile_list() {
        if !crate::sized::GROUPED_GEMM_ROUTE_COMPACTED {
            return;
        }
        let source = emitted_source(ROWS);

        assert!(!source.contains("tile_token"), "{source}");
        assert!(!source.contains("scan_counts"), "{source}");
        assert_eq!(
            source.matches("threadgroup uchar tg_shared[8192];").count(),
            1,
            "{source}"
        );
        let gemm = source
            .split("_route_prepass")
            .next()
            .expect("the gemm kernel precedes its appended prepass kernels");
        assert_eq!(
            gemm.matches("threadgroup uchar").count()
                + gemm.matches("threadgroup int ").count()
                + gemm.matches("threadgroup uint ").count(),
            1,
            "tg_shared is the only threadgroup array\n{gemm}"
        );
        assert!(
            source.contains("long a_tok = (long)tile_list[min(a_row, (long)tile_count - 1)];",),
            "{source}"
        );
        assert!(
            source.contains("long o_tok = (long)tile_list[j];"),
            "{source}"
        );
    }

    #[test]
    fn a_scan_step_pays_one_barrier_pair_and_fetches_each_route_entry_once() {
        let bound = gathered_q8_0(TOKENS);

        let source = emit(&bound, NumericPolicy::default())
            .expect("grouped kernel emits")
            .source;

        if crate::sized::GROUPED_GEMM_ROUTE_COMPACTED {
            assert!(
                !source.contains("long own_base"),
                "the gemm no longer scans the route\n{source}"
            );
            return;
        }
        let scan_start = source
            .find("long own_base")
            .expect("the scan step is emitted");
        let scan_end = source
            .find("uint tile_count")
            .expect("the tile follows the scan");
        let scan = &source[scan_start..scan_end];
        assert_eq!(scan.matches("threadgroup_barrier").count(), 2, "{scan}");
        assert_eq!(scan.matches("gather_idx0[").count(), 1, "{scan}");
    }
    #[test]
    fn the_pipeline_identity_names_the_expert_grouped_body() {
        let bound = gathered_q8_0(TOKENS);

        let identity =
            kernel_cache_key(&bound, NumericPolicy::default()).expect("identity resolves");

        assert!(identity.contains("_g10"), "{identity}");
        // `metal-gathered-packed-row` admits the gathered op as a packed row block too, so
        // `packed_row_block_stride_is_one` appends its '1' between the shape token and the width
        let shape_and_width = if cfg!(feature = "metal-gathered-packed-row") {
            "E1_w128"
        } else {
            "E_w128"
        };
        assert!(identity.contains(shape_and_width), "{identity}");
    }

    #[proxima::test]
    #[case::q2k(Codec::Q2K)]
    #[case::iq4_nl(Codec::Iq4Nl)]
    async fn a_codec_without_a_decode_description_is_rejected_by_name(#[case] codec: Codec) {
        let bound = gathered_matmul_op(TOKENS, EXPERTS, ROWS, REDUCTION);
        let weight_node = bound.operands()[0].0;
        let bound = reading_packed(bound, weight_node, codec);

        let rejection = classify(&bound)
            .err()
            .expect("an undescribed codec has no grouped path");

        assert_eq!(
            rejection,
            TiledGemmRejection::NotPackedRowBlock(PackedRowBlockRejection::NotKQuantCodec)
        );
    }

    #[proxima::test]
    #[case::config_names_no_compute_layout(None)]
    #[case::config_names_the_dequant_target(Some(default_dequant_target()))]
    async fn a_widened_scalar_expert_slab_is_refused_by_name_with_or_without_a_compute_layout(
        #[case] dequant_out: Option<FloatLayout>,
    ) {
        let bound = gathered_matmul_op(TOKENS, EXPERTS, ROWS, REDUCTION);
        let codec = widened_scalar_codec();
        let bound = reading_packed(bound.clone(), bound.operands()[0].0, codec);
        let knobs = EmitKnobs::default().with_grouped_gemm_dequant_out(dequant_out);

        let rejection = tiled_block_with_reason(
            &bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &OUTPUT_AXES,
            &knobs,
        )
        .err()
        .expect("the grouped decode does not widen a scalar slab");

        assert_eq!(
            rejection,
            TiledGemmRejection::ScalarWeightNotWidened {
                codec: codec.name().unwrap_or("unnamed")
            }
        );
    }

    #[test]
    fn below_the_grouped_per_expert_minimum_the_gather_stays_on_the_dense_kernel() {
        let bound = gathered_q8_0(BELOW_GROUPED_ROWS);

        let rejection = classify(&bound)
            .err()
            .expect("a short prefill is not grouped");

        assert!(
            matches!(rejection, TiledGemmRejection::LoweredFormRowwise),
            "{rejection:?}"
        );
    }

    const SELECTED: u32 = 8;
    const STACKED_OUTPUT_AXES: [u16; 3] = [0, 1, 2];

    fn stacked_q8_0(sequence: u32, activation_per_selected: bool) -> BoundOp {
        let bound = stacked_gathered_matmul_op(
            sequence,
            SELECTED,
            EXPERTS,
            ROWS,
            REDUCTION,
            activation_per_selected,
        );
        let weight_node = bound.operands()[0].0;
        reading_packed_lowered(bound, weight_node, Codec::Q8_0)
    }

    fn classify_stacked(bound: &BoundOp) -> Result<TiledGemmBlock, TiledGemmRejection> {
        tiled_block_with_reason(
            bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &STACKED_OUTPUT_AXES,
            &EmitKnobs::default(),
        )
    }

    #[test]
    fn a_stacked_gate_over_sequence_and_selected_axes_is_one_expert_grouped_op() {
        let bound = stacked_q8_0(crate::sized::TILED_GEMM_MIN_TOKENS as u32, false);

        let block = classify_stacked(&bound).expect("stacked gate admits");

        assert_eq!(
            block.gathered,
            Some(ExpertGather {
                slot: 0,
                route_flat: true,
                compacted: crate::sized::GROUPED_GEMM_ROUTE_COMPACTED
            })
        );
        assert_eq!(block.token_axes, vec![0, 1]);
        assert_eq!(block.feature_axes, vec![2]);
    }

    #[test]
    fn a_stacked_down_whose_activation_differs_per_selected_expert_is_admitted_too() {
        let bound = stacked_q8_0(crate::sized::TILED_GEMM_MIN_TOKENS as u32, true);

        let block = classify_stacked(&bound).expect("stacked down admits");

        assert_eq!(block.token_axes, vec![0, 1]);
        assert_eq!(block.feature_axes, vec![2]);
    }

    #[test]
    fn the_stacked_op_renders_one_kernel_that_decomposes_the_flat_token_into_both_axes() {
        let bound = stacked_q8_0(TOKENS, false);

        let kernel = emit_with_knobs(
            &bound,
            NumericPolicy::default(),
            &EmitKnobs::default().with_coord_index32(false),
        )
        .expect("stacked kernel emits");

        let depth = if crate::sized::GROUPED_GEMM_ROUTE_COMPACTED {
            1
        } else {
            u64::from(EXPERTS)
        };
        assert_eq!(kernel.grid.depth, depth);
        assert!(
            kernel
                .source
                .contains("a_c1 = (long)(a_c_rest % (uint)u.output_extents[1])"),
            "{}",
            kernel.source
        );
        assert!(
            kernel
                .source
                .contains("o_c1 = (long)(o_c_rest % (uint)u.output_extents[1])"),
            "{}",
            kernel.source
        );
        assert!(!kernel.source.contains("route_c_rest"), "{}", kernel.source);
    }

    #[test]
    fn the_stacked_pipeline_identity_differs_from_the_single_axis_one() {
        let stacked = stacked_q8_0(TOKENS, false);
        let single = gathered_q8_0(TOKENS);

        let stacked_key = kernel_cache_key(&stacked, NumericPolicy::default())
            .expect("stacked identity resolves");
        let single_key =
            kernel_cache_key(&single, NumericPolicy::default()).expect("single identity resolves");

        assert!(stacked_key.contains("F1_w128"), "{stacked_key}");
        assert_ne!(stacked_key, single_key);
    }

    #[test]
    fn a_stacked_decode_step_stays_below_the_tiled_minimum_and_keeps_the_matvec() {
        let bound = stacked_q8_0(1, false);

        let rejection = classify_stacked(&bound)
            .err()
            .expect("eight slots of one token are not a prefill");

        assert!(
            matches!(rejection, TiledGemmRejection::LoweredFormRowwise),
            "{rejection:?}"
        );
    }

    fn packed_row_block_of(bound: &BoundOp) -> Result<PackedRowBlock, PackedRowBlockRejection> {
        classify_packed_row_block(
            bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &EmitKnobs::default(),
        )
    }

    #[cfg(not(feature = "metal-gathered-packed-row"))]
    #[test]
    fn routed_rows_below_the_grouped_minimum_are_single_row_matvecs_each_on_its_own_expert() {
        for tokens in [2, 3, 4, BELOW_GROUPED_ROWS] {
            let bound = gathered_q8_0(tokens);

            let block = packed_row_block_of(&bound)
                .expect("a verify-width routed projection takes the packed matvec");

            assert!(
                block.token_axes.is_empty(),
                "{tokens} tokens: token axes {:?}",
                block.token_axes
            );
            assert_eq!(block.feature_axes, vec![0, 1], "{tokens} tokens");
        }
    }

    #[cfg(not(feature = "metal-gathered-packed-row"))]
    #[test]
    fn routed_rows_at_the_tiled_minimum_still_refuse_the_shared_weight_row_body() {
        let bound = gathered_q8_0(crate::sized::TILED_GEMM_MIN_TOKENS as u32);

        assert_eq!(
            packed_row_block_of(&bound).err(),
            Some(PackedRowBlockRejection::GatheredOperand)
        );
    }

    #[test]
    fn a_stacked_down_below_the_grouped_minimum_is_single_row_matvecs_at_every_width() {
        for sequence in 1..=BELOW_GROUPED_ROWS / SELECTED {
            let bound = stacked_q8_0(sequence, true);

            let block = packed_row_block_of(&bound)
                .expect("a stacked down at decode or verify width takes the packed matvec");

            assert!(
                block.token_axes.is_empty(),
                "{sequence} tokens: token axes {:?}",
                block.token_axes
            );
            assert_eq!(
                block.feature_axes,
                STACKED_OUTPUT_AXES.to_vec(),
                "{sequence} tokens"
            );
        }
    }

    #[test]
    fn a_stacked_gate_and_down_whose_slots_fill_the_tiles_keep_the_tiled_classification() {
        let filling_sequence = (crate::sized::TILED_GEMM_MIN_TOKENS as u32).div_ceil(SELECTED);
        for activation_per_selected in [false, true] {
            let bound = stacked_q8_0(filling_sequence, activation_per_selected);

            let block = classify_stacked(&bound).expect("slots that fill the tiles admit");

            assert_eq!(block.token_axes, vec![0, 1]);
            assert_eq!(block.feature_axes, vec![2]);
        }
    }
}

mod epilogue_operand_reuse {
    use super::*;

    const ROWS: u32 = 8;
    const REDUCTION: u32 = 256;

    fn gate_operand(node: u32) -> BoundOperand {
        let layout = Layout {
            base: 0,
            strides: vec![0_i64, 1].into(),
        };
        (NodeId(node), layout, None, None)
    }

    /// A decode-shaped packed matvec whose epilogue is `sum * (gate * gate + gate)`:
    /// the gate vector is mentioned three times, the way a fused `gelu`/`silu`
    /// mentions it once per use. `gate_nodes` names the source of each mention.
    fn matvec_with_gated_epilogue(gate_nodes: [u32; 3]) -> BoundOp {
        let mut bound = packed_row_multi_token_op(1, REDUCTION, ROWS);
        let weight_node = bound.operands()[0].0;
        let BoundOpKind::Reduce {
            epilogue_body,
            epilogue_operands,
            ..
        } = &mut bound.kind
        else {
            panic!("packed_row_multi_token_op always builds a Keep::Reduce fold")
        };
        *epilogue_operands = gate_nodes.iter().map(|node| gate_operand(*node)).collect();
        *epilogue_body = ComposedBody {
            steps: vec![
                proxima_tensor::BodyStep {
                    op: ScalarOp::Multiply,
                    args: vec![StepArg::Operand(0), StepArg::Operand(1)],
                },
                proxima_tensor::BodyStep {
                    op: ScalarOp::Add,
                    args: vec![StepArg::Step(0), StepArg::Operand(2)],
                },
                proxima_tensor::BodyStep {
                    op: ScalarOp::Multiply,
                    args: vec![StepArg::Operand(3), StepArg::Step(1)],
                },
            ],
        };
        reading_packed(bound, weight_node, Codec::Q4_0)
    }

    #[test]
    fn aliases_map_every_mention_of_one_tensor_to_its_first() {
        let operands = vec![
            gate_operand(7),
            gate_operand(7),
            gate_operand(9),
            gate_operand(7),
            gate_operand(9),
        ];

        assert_eq!(operand_aliases(&operands), vec![0, 0, 2, 0, 2]);
    }

    #[test]
    fn the_same_source_at_a_different_layout_is_not_an_alias() {
        let mut shifted = gate_operand(7);
        shifted.1.base = 4;

        assert_eq!(operand_aliases(&[gate_operand(7), shifted]), vec![0, 1]);
    }

    #[test]
    fn a_repeated_epilogue_operand_is_loaded_from_device_memory_once() {
        let bound = matvec_with_gated_epilogue([7, 7, 7]);

        let source = emit(&bound, NumericPolicy::default())
            .expect("emits")
            .source;

        assert_eq!(
            source.matches("epi_scratch[0] = epi0[").count(),
            1,
            "the first mention loads the gate:\n{source}"
        );
        assert!(
            !source.contains("= epi1[") && !source.contains("= epi2["),
            "the second and third mentions must not load the gate again:\n{source}"
        );
        assert!(
            source.contains("epi_scratch[1] = epi_scratch[0];")
                && source.contains("epi_scratch[2] = epi_scratch[0];"),
            "later mentions reuse the first load:\n{source}"
        );
    }

    #[test]
    fn distinct_epilogue_operands_each_keep_their_own_load() {
        let bound = matvec_with_gated_epilogue([7, 8, 9]);

        let source = emit(&bound, NumericPolicy::default())
            .expect("emits")
            .source;

        assert!(
            source.contains("= epi0[") && source.contains("= epi1[") && source.contains("= epi2["),
            "three different tensors are three loads:\n{source}"
        );
    }

    #[test]
    fn the_repeat_pattern_is_part_of_the_pipeline_identity() {
        let repeated = matvec_with_gated_epilogue([7, 7, 7]);
        let distinct = matvec_with_gated_epilogue([7, 8, 9]);
        let policy = NumericPolicy::default();

        let repeated_key = kernel_cache_key(&repeated, policy).expect("keys");
        let distinct_key = kernel_cache_key(&distinct, policy).expect("keys");

        assert_ne!(
            repeated_key, distinct_key,
            "two reduces that differ only in which epilogue operands repeat render different loads"
        );
        assert!(repeated_key.contains("_al_e_0_0_0"), "{repeated_key}");
        assert!(!distinct_key.contains("_al"), "{distinct_key}");
    }

    /// `sum(x * x)` over `[rows, k]`: bind keeps one operand slot per mention,
    /// so the fold reads `x` twice.
    fn sum_of_squares_op(rows: u32, k: u32) -> BoundOp {
        let mut program = Vec::new();
        let x = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(rows), Extent::Static(k)],
                name: None,
            },
        );
        let squared = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: vec![
                    (x, IndexMap::Affine(map::projection(2, &[0, 1]))),
                    (x, IndexMap::Affine(map::projection(2, &[0, 1]))),
                ],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: squared,
                in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
                out_map: IndexMap::Affine(map::projection(2, &[0])),
                keep: Keep::Reduce,
                name: Some("sumsq".into()),
            }),
        );
        let shapes = infer(&program, &[]).expect("sum of squares infers");
        bind(
            &program,
            &shapes,
            &[terminal(&program)],
            NumericPolicy::default(),
        )
        .expect("sum of squares lowers")
        .into_iter()
        .next()
        .expect("one fused bound emitted")
    }

    #[test]
    fn a_cooperative_fold_keeps_its_duplicate_operand_load() {
        let bound = sum_of_squares_op(4, 1536);
        assert_eq!(bound.operands().len(), 2, "bind keeps one slot per mention");

        let source = emit(&bound, NumericPolicy::llama_relaxed())
            .expect("emits")
            .source;

        assert!(
            source.contains("in0[walk0") && source.contains("in1[walk1"),
            "the fold loads each mention: a 26B prefill norm kernel read the same data \
             with one load and cost the step 1.4% more:\n{source}"
        );
    }

    #[test]
    fn a_round_batched_reduce_carries_its_epilogue_repeats_in_its_identity() {
        let reduce = matvec_with_gated_epilogue([7, 7, 7]);
        let BoundOp {
            node,
            dtype,
            extents,
            kind,
            ..
        } = reduce;
        let BoundOpKind::Reduce {
            element_body,
            reduce_op,
            init,
            keep,
            operands,
            output_axes,
            out_layout,
            out_scatter,
            epilogue_body,
            epilogue_operands,
            epilogue_broadcast_axes,
            accumulator: _,
        } = kind
        else {
            panic!("packed_row_multi_token_op always builds a Keep::Reduce fold")
        };
        let batched = BoundOp::new(
            node,
            dtype,
            extents,
            BoundOpKind::RoundBatchedReduce {
                element_body,
                reduce_op,
                init,
                keep,
                operands,
                output_axes,
                out_layout,
                out_scatter,
                epilogue_body,
                epilogue_operands,
                epilogue_broadcast_axes,
                round_count: 2,
                round_routes: vec![node; 2],
                round_outputs: vec![node; 2],
            },
        );

        assert_eq!(
            operand_alias_cache_token(&batched).as_deref(),
            Some("_al_e_0_0_0")
        );
    }

    #[test]
    fn a_fused_epilogue_finishes_each_row_of_the_simdgroup_on_its_own_lane() {
        let bound = matvec_with_gated_epilogue([7, 8, 9]);

        let source = emit(&bound, NumericPolicy::default())
            .expect("emits")
            .source;

        assert!(
            source.contains("if (lane < 4u) {"),
            "four rows per simdgroup, one lane each:\n{source}"
        );
        assert!(
            source.contains("reduced_row3 = simd_sum(sumf[3]);"),
            "every row is combined across the simdgroup before the lanes split:\n{source}"
        );
        assert!(
            !source.contains("if (lane == 0u && flat < u.output_total)"),
            "the epilogue must not run row after row on lane 0:\n{source}"
        );
    }

    #[test]
    fn a_plain_matvec_finishes_each_row_of_the_simdgroup_on_its_own_lane() {
        let bound = packed_row_multi_token_op(1, REDUCTION, ROWS);
        let weight_node = bound.operands()[0].0;
        let bound = reading_packed(bound, weight_node, Codec::Q4_0);

        let source = emit(&bound, NumericPolicy::default())
            .expect("emits")
            .source;

        assert!(
            source.contains("if (lane < 4u) {"),
            "four rows per simdgroup, one lane each:\n{source}"
        );
        assert!(
            source.contains("long out_offset = u.out_base + flat * u.out_strides["),
            "a single non-unit output axis addresses the store with one term:\n{source}"
        );
        assert!(
            !source.contains("if (lane == 0u && flat < u.output_total)"),
            "no row waits behind lane 0:\n{source}"
        );
    }
}

#[cfg(feature = "metal-tiled-gemm")]
mod tiled_decode_description {
    use super::*;

    const DESCRIBED_CODECS: [Codec; 9] = [
        Codec::Q4_0,
        Codec::Q5_0,
        Codec::Q5_1,
        Codec::Q8_0,
        Codec::Float16,
        Codec::Q3K,
        Codec::Q4K,
        Codec::Q5K,
        Codec::Q6K,
    ];
    fn default_schedule() -> EmitKnobs {
        EmitKnobs::default()
    }

    fn wide_schedule() -> EmitKnobs {
        EmitKnobs::default().with_tiled_gemm_mm_layout(false)
    }

    fn per_row_schedule() -> EmitKnobs {
        EmitKnobs::default()
            .with_tiled_gemm_mm_layout(false)
            .with_tiled_gemm_wide_weight_stage(false)
    }

    fn dense_source(codec: Codec, schedule: &EmitKnobs) -> String {
        let bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, TILED_FULL_TILE_FEATURES);
        let bound = reading_packed(bound.clone(), bound.operands()[0].0, codec);
        emit_with_knobs(
            &bound,
            NumericPolicy::bit_exact().with_input_rounding(true),
            schedule,
        )
        .unwrap_or_else(|error| panic!("{codec:?} emits a tiled kernel: {error}"))
        .source
    }

    fn described(codec: Codec) -> TiledDecode {
        tiled_decode(codec).unwrap_or_else(|| panic!("{codec:?} has a tiled decode description"))
    }

    #[test]
    fn every_description_agrees_with_the_codec_geometry_and_defines_exactly_its_function() {
        let mut functions = BTreeSet::new();
        for codec in DESCRIBED_CODECS {
            let decode = described(codec);

            assert!(
                decode.block_elements.is_multiple_of(DECODE_RUN_ELEMENTS),
                "{codec:?}: a block holds a whole number of decode runs"
            );
            assert!(
                STAGED_K_STEP_ELEMENTS.is_multiple_of(decode.block_elements)
                    || decode.block_elements.is_multiple_of(STAGED_K_STEP_ELEMENTS),
                "{codec:?}: a K step never straddles a block, so one of the two must divide the other"
            );
            if codec == Codec::Float16 {
                assert_eq!(
                    decode.block_bytes,
                    decode.block_elements * 2,
                    "a flat half array"
                );
            } else {
                assert_eq!(
                    decode.block_elements,
                    codec_block_elements(codec) as u64,
                    "{codec:?}"
                );
                assert_eq!(
                    decode.block_bytes,
                    codec_block_bytes(codec) as u64,
                    "{codec:?}"
                );
            }
            let signature = format!(
                "static inline void {}(device const uchar *block, uint slot, thread half *out)",
                decode.function
            );
            assert!(
                decode.msl(default_dequant_target()).contains(&signature),
                "{codec:?}: `{signature}` missing from its msl"
            );
            let expected_functions = 1 + usize::from(decode.has_word_variant());
            assert_eq!(
                decode
                    .msl(default_dequant_target())
                    .matches("static inline void")
                    .count(),
                expected_functions,
                "{codec:?}: a description's msl defines its own function and, when the layout proves word alignment, its `_words` twin"
            );
            if !decode.has_word_variant() {
                assert_eq!(
                    decode.call("blk", "slot", "out"),
                    format!("{}(blk, slot, out)", decode.function)
                );
            }
            assert!(
                functions.insert(decode.function),
                "{codec:?}: function names are unique"
            );
        }
        assert_eq!(functions.len(), DESCRIBED_CODECS.len());
    }

    #[proxima::test]
    #[case::q2k(Codec::Q2K)]
    #[case::q4_1(Codec::Q4_1)]
    #[case::q8_k(Codec::Q8K)]
    #[case::iq4_nl(Codec::Iq4Nl)]
    #[case::mxfp4(Codec::Mxfp4)]
    async fn codecs_without_a_description_have_no_chunk_width(#[case] codec: Codec) {
        assert_eq!(tiled_decode(codec), None);
        assert_eq!(tiled_gemm_codec_chunk_width(codec), 0);
        assert!(!tiled_gemm_block_k_chunk_aligned(
            32,
            tiled_gemm_codec_chunk_width(codec)
        ));
    }

    #[test]
    fn a_widened_scalar_codec_has_a_chunk_width_of_one_k_step() {
        let codec = widened_scalar_codec();

        assert_eq!(tiled_gemm_codec_chunk_width(codec), STAGED_K_STEP_ELEMENTS);
        assert!(tiled_gemm_block_k_chunk_aligned(
            STAGED_K_STEP_ELEMENTS,
            tiled_gemm_codec_chunk_width(codec)
        ));
    }

    #[test]
    fn every_described_codec_stages_one_k_step_per_chunk_and_block_k_must_be_whole_decode_runs() {
        for codec in DESCRIBED_CODECS {
            assert_eq!(
                tiled_gemm_codec_chunk_width(codec),
                STAGED_K_STEP_ELEMENTS,
                "{codec:?}"
            );
        }
        let cases: [(u64, u64, bool); 7] = [
            (32, 32, true),
            (64, 32, true),
            (16, 32, true),
            (8, 32, false),
            (48, 32, false),
            (24, 32, false),
            (32, 0, false),
        ];
        for (block_k, chunk_width, aligned) in cases {
            assert_eq!(
                tiled_gemm_block_k_chunk_aligned(block_k, chunk_width),
                aligned,
                "block_k {block_k} against chunk_width {chunk_width}"
            );
        }
    }

    #[proxima::test]
    #[case::q4_0(Codec::Q4_0)]
    #[case::q5_0(Codec::Q5_0)]
    #[case::q5_1(Codec::Q5_1)]
    #[case::q8_0(Codec::Q8_0)]
    #[case::float16(Codec::Float16)]
    #[case::q3k(Codec::Q3K)]
    #[case::q4k(Codec::Q4K)]
    #[case::q5k(Codec::Q5K)]
    #[case::q6k(Codec::Q6K)]
    async fn a_described_codec_at_prefill_width_is_admitted_and_stages_through_its_own_description(
        #[case] codec: Codec,
    ) {
        let bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, TILED_FULL_TILE_FEATURES);
        let bound = reading_packed_lowered(bound.clone(), bound.operands()[0].0, codec);
        let block = lowered_tiled_block(
            &bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &[1, 0],
            &default_schedule(),
        )
        .ok()
        .unwrap_or_else(|| panic!("{codec:?} must take the tiled GEMM at prefill width"));
        assert_eq!(block.codec, codec);
        assert_eq!(block.gathered, None);

        let source = dense_source(codec, &default_schedule());
        let decode = described(codec);
        assert!(source.contains("simdgroup_multiply_accumulate"), "{source}");
        assert!(
            source.contains(&decode.call("wws_blk0", "wws_slot0", "decoded")),
            "{codec:?} must decode at the per-thread cursor:\n{source}"
        );
        assert!(
            source.contains(&*decode.msl(default_dequant_target())),
            "{codec:?}: its description's msl is spliced:\n{source}"
        );
        for other in DESCRIBED_CODECS.into_iter().filter(|other| *other != codec) {
            assert!(
                !source.contains(&*described(other).msl(default_dequant_target())),
                "{codec:?}: {other:?}'s description must not be spliced into this kernel"
            );
        }
        assert!(
            source.contains("device const uchar *weight_bytes = (device const uchar *)in0;"),
            "every cursor counts bytes off one byte view of the weight binding:\n{source}"
        );
    }

    #[proxima::test]
    #[case::q4_0(Codec::Q4_0)]
    #[case::q5_0(Codec::Q5_0)]
    #[case::q5_1(Codec::Q5_1)]
    #[case::q8_0(Codec::Q8_0)]
    #[case::float16(Codec::Float16)]
    #[case::q3k(Codec::Q3K)]
    #[case::q4k(Codec::Q4K)]
    #[case::q5k(Codec::Q5K)]
    #[case::q6k(Codec::Q6K)]
    async fn the_wide_and_per_row_schedules_decode_through_the_same_description(
        #[case] codec: Codec,
    ) {
        let decode = described(codec);

        let wide = dense_source(codec, &wide_schedule());
        assert!(
            wide.contains(&decode.call("wws_blk0", "wws_slot0", "wws_decoded")),
            "{codec:?} wide schedule:\n{wide}"
        );
        assert!(
            !wide.contains("mm_weight_store"),
            "{codec:?}: the wide schedule keeps the row-major tile"
        );

        let per_row = dense_source(codec, &per_row_schedule());
        assert!(
            per_row.contains(&decode.call("blk", "slot + 0u", "decoded")),
            "{codec:?} per-row schedule:\n{per_row}"
        );
        assert!(
            !per_row.contains("wws_blk0"),
            "{codec:?}: the per-row schedule has no per-thread cursor"
        );
        assert!(
            per_row.contains(&*decode.msl(default_dequant_target())),
            "{codec:?}: its description's msl is spliced"
        );
    }

    #[test]
    fn the_cursor_advances_a_whole_block_when_the_block_divides_the_k_step_and_wraps_the_slot_otherwise()
     {
        let whole_block = [
            (Codec::Q4_0, Q4_0_BLOCK_BYTES),
            (Codec::Q5_0, Q5_0_BLOCK_BYTES),
            (Codec::Q5_1, Q5_1_BLOCK_BYTES),
            (Codec::Q8_0, Q8_0_BLOCK_BYTES),
            (Codec::Float16, 2 * STAGED_K_STEP_ELEMENTS as usize),
        ];
        for (codec, block_bytes) in whole_block {
            let source = dense_source(codec, &default_schedule());
            assert!(
                source.contains(&format!("wws_blk0 += 1u * {block_bytes};")),
                "{codec:?}: one block per K step:\n{source}"
            );
            assert!(
                !source.contains("wws_slot0 +="),
                "{codec:?}: the slot never moves"
            );
        }

        let wrapping = [
            (Codec::Q3K, Q3K_BLOCK_BYTES),
            (Codec::Q4K, Q4K_BLOCK_BYTES),
            (Codec::Q5K, Q5K_BLOCK_BYTES),
            (Codec::Q6K, Q6K_BLOCK_BYTES),
        ];
        for (codec, block_bytes) in wrapping {
            let source = dense_source(codec, &default_schedule());
            assert!(source.contains("wws_slot0 += 32u;"), "{codec:?}:\n{source}");
            assert!(
                source.contains(&format!(
                    "if (wws_slot0 >= 256u) {{ wws_slot0 -= 256u; wws_blk0 += {block_bytes}u; }}"
                )),
                "{codec:?}: wrap into the next super-block:\n{source}"
            );
        }
    }

    #[test]
    fn a_float16_weight_binds_bytes_and_the_cursor_views_them_without_a_typed_cast() {
        let source = dense_source(Codec::Float16, &default_schedule());

        assert!(
            source.contains("device const uchar* in0 [[buffer(0)]]"),
            "{source}"
        );
        assert!(
            source.contains("device const uchar *weight_bytes = (device const uchar *)in0;"),
            "{source}"
        );
    }

    #[proxima::test]
    #[case::q8_0(Codec::Q8_0, 160)]
    #[case::q5_0(Codec::Q5_0, 288)]
    #[case::q5_1(Codec::Q5_1, 96)]
    #[case::float16(Codec::Float16, 224)]
    async fn a_flat_codec_is_admitted_at_any_whole_block_extent_the_row_blocked_kernel_refuses(
        #[case] codec: Codec,
        #[case] reduction: u32,
    ) {
        let bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, reduction, 4);
        let bound = reading_packed_lowered(bound.clone(), bound.operands()[0].0, codec);
        let codecs = bound.operand_formats().collect::<Vec<_>>();

        let tiled = lowered_tiled_block(&bound, &codecs, &[1, 0], &EmitKnobs::default());
        let row_blocked = classify_packed_row_block(&bound, &codecs, &EmitKnobs::default());

        assert!(
            tiled.is_ok(),
            "{codec:?} at K={reduction}: {:?}",
            tiled.err()
        );
        assert!(
            row_blocked.is_err(),
            "{codec:?} at K={reduction} is not a multiple of the 256-element row-blocked span"
        );
    }

    #[proxima::test]
    #[case::q3k(Codec::Q3K)]
    #[case::q5k(Codec::Q5K)]
    #[case::q6k(Codec::Q6K)]
    async fn a_k_quant_extent_that_is_not_a_whole_super_block_is_refused_by_extent(
        #[case] codec: Codec,
    ) {
        let bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 288, 4);
        let bound = reading_packed(bound.clone(), bound.operands()[0].0, codec);

        let rejection = tiled_block_with_reason(
            &bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &[1, 0],
            &EmitKnobs::default(),
        )
        .err();

        assert_eq!(
            rejection,
            Some(TiledGemmRejection::NotPackedRowBlock(
                PackedRowBlockRejection::ExtentNotBlockMultiple { extent: 288 }
            ))
        );
    }

    #[test]
    fn the_q4_0_switch_is_q4_0s_alone_and_names_the_codec_it_turned_off() {
        let bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
        let q4_0 = reading_packed(bound.clone(), bound.operands()[0].0, Codec::Q4_0);
        let q8_0 = reading_packed(bound.clone(), bound.operands()[0].0, Codec::Q8_0);
        let knobs = EmitKnobs::default().with_tiled_gemm_q4_0(false);
        let classify = |packed: &BoundOp| {
            let packed = &lowered(packed, NumericPolicy::default(), &knobs);
            tiled_block_with_reason(
                packed,
                &packed.operand_formats().collect::<Vec<_>>(),
                &[1, 0],
                &knobs,
            )
            .err()
        };

        assert_eq!(
            classify(&q4_0),
            Some(TiledGemmRejection::LoweredFormRowwise)
        );
        assert_eq!(classify(&q8_0), None, "the Q4_0 switch is Q4_0's alone");
    }

    #[proxima::test]
    #[case::q8_0(Codec::Q8_0)]
    #[case::q5_0(Codec::Q5_0)]
    #[case::q5_1(Codec::Q5_1)]
    #[case::float16(Codec::Float16)]
    #[case::q3k(Codec::Q3K)]
    #[case::q5k(Codec::Q5K)]
    #[case::q6k(Codec::Q6K)]
    async fn the_disable_list_keeps_exactly_the_named_codecs_on_the_row_blocked_or_generic_kernel(
        #[case] codec: Codec,
    ) {
        let bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
        let bound = reading_packed(bound.clone(), bound.operands()[0].0, codec);
        let classify = |disable: &[Codec]| {
            let knobs =
                EmitKnobs::default().with_tiled_gemm_disable(disable.to_vec());
            let bound = lowered(&bound, NumericPolicy::default(), &knobs);
            tiled_block_with_reason(
                &bound,
                &bound.operand_formats().collect::<Vec<_>>(),
                &[1, 0],
                &knobs,
            )
            .err()
        };
        let other = Codec::ALL
            .iter()
            .copied()
            .find(|format| *format != codec)
            .expect("a format other than the case codec");

        assert_eq!(
            classify(&[]),
            None,
            "{codec:?}: nothing is disabled by default"
        );
        assert_eq!(
            classify(&[other, codec]),
            Some(TiledGemmRejection::LoweredFormRowwise),
            "{codec:?}: a listed codec is kept off"
        );
        assert_eq!(
            classify(&[other]),
            None,
            "{codec:?}: a list naming another codec leaves it on"
        );
    }

    fn classify_widened_scalar(knobs: &EmitKnobs) -> Option<TiledGemmRejection> {
        let bound = tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
        let bound = reading_packed(bound.clone(), bound.operands()[0].0, widened_scalar_codec());
        tiled_block_with_reason(
            &bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &[1, 0],
            knobs,
        )
        .err()
    }

    #[test]
    fn a_scalar_weight_off_the_dequant_target_is_rejected_when_config_names_no_compute_layout() {
        let knobs = EmitKnobs::default().with_grouped_gemm_dequant_out(None);

        assert_eq!(
            classify_widened_scalar(&knobs),
            Some(TiledGemmRejection::ScalarWeightNotWidened {
                codec: widened_scalar_codec().name().unwrap_or("unnamed"),
            })
        );
    }

    #[test]
    fn a_scalar_weight_off_the_dequant_target_is_admitted_when_config_names_a_compute_layout() {
        let knobs =
            EmitKnobs::default().with_grouped_gemm_dequant_out(Some(default_dequant_target()));

        assert_eq!(classify_widened_scalar(&knobs), None);
    }

    #[test]
    fn a_kernel_off_the_tiled_path_carries_no_description() {
        let bound = matmul_op(4, 256, 5);
        let bound = reading_packed(bound.clone(), bound.operands()[0].0, Codec::Q5_0);

        let source = emit(&bound, NumericPolicy::default())
            .expect("emits")
            .source;

        assert!(!source.contains("dequant_half16"), "{source}");
    }
}

#[cfg(feature = "metal-grouped-gemm")]
mod expert_grouped_decode_description {
    use super::*;

    const TOKENS: u32 = 300;
    const EXPERTS: u32 = 8;
    const ROWS: u32 = 192;
    const REDUCTION: u32 = 512;

    const DESCRIBED_CODECS: [Codec; 9] = [
        Codec::Q4_0,
        Codec::Q5_0,
        Codec::Q5_1,
        Codec::Q8_0,
        Codec::Float16,
        Codec::Q3K,
        Codec::Q4K,
        Codec::Q5K,
        Codec::Q6K,
    ];

    fn gathered(codec: Codec) -> BoundOp {
        let bound = gathered_matmul_op(TOKENS, EXPERTS, ROWS, REDUCTION);
        reading_packed_lowered(bound.clone(), bound.operands()[0].0, codec)
    }

    const SHARED_STAGES: [&str; 12] = [
        "threadgroup half *weight_tile = (threadgroup half *)tg_shared;",
        "threadgroup float *out_tile = (threadgroup float *)tg_shared;",
        "half w_regs[16];",
        "float4 a_regs[2];",
        "device const float *a_ptr = in1",
        "device const float4 *a_src = (device const float4 *)a_ptr;",
        "threadgroup half *w_slot = weight_tile",
        "simdgroup_float8x8 acc[8];",
        "make_filled_simdgroup_matrix<float, 8>(0.0f)",
        "threadgroup const half *lsma = weight_tile",
        "simdgroup_half8x8 ma[4];",
        "threadgroup float *temp_str = out_tile",
    ];

    fn assert_renders_stages(
        codec: Codec,
        knobs: &EmitKnobs,
        policy: NumericPolicy,
        stages: &[&str],
    ) {
        let bound = gathered(codec);
        let source = emit_with_knobs(&bound, policy, knobs)
            .expect("grouped kernel emits")
            .source;
        for stage in SHARED_STAGES.iter().chain(stages) {
            assert!(
                source.contains(stage),
                "{codec:?}: `{stage}` missing:\n{source}"
            );
        }
    }

    #[proxima::test]
    #[case::iq4_xs(Codec::Iq4Xs)]
    #[case::q5k(Codec::Q5K)]
    async fn explicit_half_staging_renders_the_half_activation_tile_and_mma(#[case] codec: Codec) {
        let storage = GroupedGemmFormats::staged_at(default_dequant_target());
        let formats =
            GroupedGemmFormats::with_activation_tile(storage.weight_tile, storage.weight_tile);
        assert_eq!(formats.activation_tile, storage.weight_tile);
        assert_eq!(formats.mma_b, formats.activation_tile);
        assert_eq!(formats.accumulator, storage.accumulator);
        let knobs = EmitKnobs::default()
            .with_coord_index32(false)
            .with_tiled_gemm_staging(Some(formats.activation_tile));
        assert_renders_stages(
            codec,
            &knobs,
            NumericPolicy::bit_exact().with_input_rounding(true),
            &[
                "threadgroup half *act_tile = (threadgroup half *)(tg_shared + ",
                "threadgroup half4 *a_slot = (threadgroup half4 *)(act_tile",
                "a_slot[0] = half4(a_regs[0]); a_slot[1] = half4(a_regs[1]);",
                "threadgroup const half *lsmb = act_tile",
                "simdgroup_half8x8 mb[2];",
            ],
        );
    }

    #[proxima::test]
    #[case::iq4_xs(Codec::Iq4Xs)]
    #[case::q5k(Codec::Q5K)]
    async fn default_staging_preserves_the_f32_activation_source(#[case] codec: Codec) {
        let formats = GroupedGemmFormats::staged_at(default_dequant_target());
        assert_eq!(formats.activation_tile, formats.activation_source);
        assert_eq!(formats.mma_b, formats.activation_tile);
        let knobs = EmitKnobs::default().with_coord_index32(false);
        assert_renders_stages(
            codec,
            &knobs,
            NumericPolicy::bit_exact().with_input_rounding(true),
            &[
                "threadgroup float *act_tile = (threadgroup float *)(tg_shared + ",
                "threadgroup float4 *a_slot = (threadgroup float4 *)(act_tile",
                "threadgroup const float *lsmb = act_tile",
                "simdgroup_float8x8 mb[2];",
            ],
        );
    }

    #[test]
    fn a_level_codec_op_the_tiled_path_renders_stages_no_level_table() {
        let knobs = EmitKnobs::default();
        let mut checked = 0;
        for codec in Codec::every().filter(|codec| matches!(codec, Codec::Levels(_))) {
            let bound = gathered(codec);
            let lowered_op = lowered(&bound, NumericPolicy::default(), &knobs);
            let quantized = lowered_op.operand_formats().collect::<Vec<_>>();
            let BoundOpKind::Reduce { output_axes, .. } = &lowered_op.kind else {
                panic!("{codec:?}: a gathered product lowers to a reduce");
            };
            if lowered_tiled_block(&lowered_op, &quantized, output_axes, &knobs)
                .ok()
                .is_none()
            {
                continue;
            }
            let source = emit_with_knobs(&bound, NumericPolicy::default(), &knobs)
                .expect("the tiled kernel emits")
                .source;

            assert_eq!(
                packed_row_level_stage_words(&lowered_op, &quantized, &knobs),
                None,
                "{codec:?}"
            );
            assert!(!source.contains("stage_tid"), "{codec:?}:\n{source}");
            checked += 1;
        }
        assert!(
            checked > 0,
            "no level codec took the tiled path, so the exclusion is unexercised"
        );
    }

    #[test]
    fn grouped_kernel_reads_the_bound_half_producer_and_preserves_the_stage() {
        let bound = gathered(
            Codec::ALL
                .into_iter()
                .find(|codec| tiled_decode(*codec).is_some())
                .expect("one tile decoder"),
        );
        let node = bound.operands()[1].0;
        let storage = GroupedGemmFormats::staged_at(default_dequant_target());
        let narrow =
            layout_render::hardware_stage_type(&storage.weight_tile).expect("the tile scalar");
        let knobs = EmitKnobs::default()
            .with_operand_dtypes(BTreeMap::from([(node, DType::Layout(storage.weight_tile))]))
            .with_grouped_gemm_activation_source(Some(storage.activation_source));
        let rendered = emit_with_knobs(&bound, NumericPolicy::bit_exact(), &knobs)
            .expect("the bound activation is usable");
        assert!(
            rendered
                .source
                .contains(&format!("device const {}* in1", narrow.scalar))
        );
        assert!(
            rendered
                .source
                .contains(&format!("device const {} *a_ptr = in1", narrow.scalar))
        );
        assert!(rendered.source.contains(&format!(
                    "{} mb[2];",
                    narrow.matrix().expect("the tile scalar has a fragment type")
                )));
        let key = kernel_cache_key_with_knobs(&bound, NumericPolicy::bit_exact(), &knobs)
            .expect("the bound producer layout keys the pipeline");
        let wide =
            kernel_cache_key_with_knobs(&bound, NumericPolicy::bit_exact(), &EmitKnobs::default())
                .expect("wide control keys the pipeline");
        assert_ne!(key, wide);
    }

    fn grouped_source(codec: Codec, knobs: &EmitKnobs) -> String {
        let bound = gathered(codec);
        emit_with_knobs(
            &bound,
            NumericPolicy::bit_exact().with_input_rounding(true),
            knobs,
        )
        .expect("grouped kernel emits")
        .source
    }

    fn grouped_key(codec: Codec, knobs: &EmitKnobs) -> String {
        let bound = gathered(codec);
        kernel_cache_key_with_knobs(
            &bound,
            NumericPolicy::bit_exact().with_input_rounding(true),
            knobs,
        )
        .expect("grouped kernel keys")
    }

    #[test]
    fn a_weight_lowered_to_another_stage_renders_that_stage_and_changes_the_kernel_key() {
        let codec = Codec::ALL
            .into_iter()
            .find(|codec| {
                matches!(
                    tiled_decode(*codec).map(|decode| decode.source),
                    Some(DecodeSource::Static(_))
                )
            })
            .expect("a codec with a described decode");
        let bound = gathered(codec);
        let knobs = EmitKnobs::default().with_coord_index32(false);
        let granted = NumericPolicy::bit_exact().with_input_rounding(true);
        let refused = NumericPolicy::bit_exact();
        let stage_under = |policy| lowered(&bound, policy, &knobs).contraction_weight_stage;
        let operand = default_dequant_target();
        assert_eq!(stage_under(granted), Some(Codec::Scalar(operand)));
        assert_ne!(
            stage_under(refused),
            stage_under(granted),
            "the policy moves the stage"
        );

        let granted_key =
            kernel_cache_key_with_knobs(&bound, granted, &knobs).expect("granted keys");
        let refused_key =
            kernel_cache_key_with_knobs(&bound, refused, &knobs).expect("refused keys");
        assert!(refused_key.contains("_gdequant_out_"), "{refused_key}");
        assert!(!granted_key.contains("_gdequant_out_"), "{granted_key}");
        assert_ne!(granted_key, refused_key);

        let narrow = layout_render::hardware_stage_type(&operand)
            .expect("the operand has a metal type")
            .scalar;
        let signature = format!("thread {narrow} *out");
        let granted_source = emit_with_knobs(&bound, granted, &knobs)
            .expect("granted emits")
            .source;
        let refused_source = emit_with_knobs(&bound, refused, &knobs)
            .expect("refused emits")
            .source;
        assert!(granted_source.contains(&signature), "{granted_source}");
        assert!(!refused_source.contains(&signature), "{refused_source}");
    }

    #[test]
    fn the_default_knobs_resolve_to_the_default_formats_and_staging_seeds_the_activation_tile() {
        let stage = default_dequant_target();
        assert_eq!(
            EmitKnobs::default().grouped_gemm_formats(stage),
            GroupedGemmFormats::staged_at(stage)
        );
        let config = GroupedGemmFormats::staged_at(stage);
        let source =
            EmitKnobs::default().with_grouped_gemm_activation_source(Some(config.weight_tile));
        assert_eq!(
            source.grouped_gemm_formats(stage).activation_tile,
            config.weight_tile
        );
        let staged = source.with_tiled_gemm_staging(Some(config.activation_source));
        assert_eq!(
            staged.grouped_gemm_formats(stage).activation_tile,
            config.activation_source
        );
        let explicit = staged.with_grouped_gemm_activation_tile(Some(config.weight_tile));
        assert_eq!(
            explicit.grouped_gemm_formats(stage).activation_tile,
            config.weight_tile
        );
        assert_eq!(
            explicit.grouped_gemm_formats(stage).mma_b,
            config.weight_tile
        );
    }

    #[test]
    fn each_renderable_stage_override_changes_the_source_and_the_kernel_key() {
        let base = EmitKnobs::default();
        let codec = Codec::Q5K;
        let bound = gathered(codec);
        let activation = bound.operands()[1].0;
        let storage = GroupedGemmFormats::staged_at(default_dequant_target());
        let overrides: [(&str, EmitKnobs); 3] = [
            (
                "bound activation producer",
                base.clone().with_operand_dtypes(BTreeMap::from([(
                    activation,
                    DType::Layout(storage.weight_tile),
                )])),
            ),
            (
                "activation_tile+mma_b",
                base.clone()
                    .with_grouped_gemm_activation_tile(Some(FloatLayout::BF16)),
            ),
            (
                "accumulator+out_tile",
                base.clone()
                    .with_grouped_gemm_accumulator(Some(FloatLayout::F16))
                    .with_grouped_gemm_out_tile(Some(FloatLayout::F16)),
            ),
        ];
        let default_source = grouped_source(codec, &base);
        let default_key = grouped_key(codec, &base);
        let mut keys = vec![default_key];
        for (name, knobs) in &overrides {
            assert!(knobs.grouped_gemm_stage_faults().is_empty(), "{name}");
            assert_ne!(
                grouped_source(codec, knobs),
                default_source,
                "{name} must change the source"
            );
            keys.push(grouped_key(codec, knobs));
        }
        let distinct: BTreeSet<&String> = keys.iter().collect();
        assert_eq!(
            distinct.len(),
            keys.len(),
            "no two configs share a kernel key: {keys:?}"
        );
    }

    #[test]
    fn a_weight_stage_override_changes_the_key_and_is_refused_at_emit() {
        let knobs = EmitKnobs::default().with_grouped_gemm_weight_tile(Some(FloatLayout::BF16));
        assert_ne!(
            grouped_key(Codec::Q5K, &knobs),
            grouped_key(Codec::Q5K, &EmitKnobs::default())
        );
        let bound = gathered(Codec::Q5K);
        let refusal = emit_with_knobs(&bound, NumericPolicy::default(), &knobs).err();
        assert!(
            matches!(refusal, Some(EmitError::RenderKindMismatch { .. })),
            "{refusal:?}"
        );
    }

    #[test]
    fn a_stage_layout_with_no_metal_type_is_refused_not_rendered_as_a_fallback() {
        let bound = gathered(Codec::Q5K);
        let node = bound.node;
        let formats = GroupedGemmFormats {
            weight_tile: FloatLayout::E4M3FN,
            weight_regs: FloatLayout::E4M3FN,
            mma_a: FloatLayout::E4M3FN,
            dequant_out: FloatLayout::E4M3FN,
            ..GroupedGemmFormats::staged_at(default_dequant_target())
        };
        let refusal = GroupedStages::resolve(node, &formats)
            .err()
            .expect("e4m3 has no metal type");
        assert!(
            matches!(refusal, EmitError::RenderKindMismatch { .. }),
            "{refusal:?}"
        );
    }

    #[test]
    fn the_grouped_k_step_is_the_staged_k_step_every_description_divides_into_or_out_of() {
        assert_eq!(GROUPED_TILE_DEPTH, STAGED_K_STEP_ELEMENTS);
        for codec in DESCRIBED_CODECS {
            let decode = tiled_decode(codec).expect("described");
            assert!(
                GROUPED_TILE_DEPTH.is_multiple_of(decode.block_elements)
                    || decode.block_elements.is_multiple_of(GROUPED_TILE_DEPTH),
                "{codec:?}"
            );
        }
    }

    #[proxima::test]
    #[case::q4_0(Codec::Q4_0)]
    #[case::q5_0(Codec::Q5_0)]
    #[case::q5_1(Codec::Q5_1)]
    #[case::q8_0(Codec::Q8_0)]
    #[case::float16(Codec::Float16)]
    #[case::q3k(Codec::Q3K)]
    #[case::q4k(Codec::Q4K)]
    #[case::q5k(Codec::Q5K)]
    #[case::q6k(Codec::Q6K)]
    async fn a_described_expert_codec_is_admitted_and_stages_through_the_shared_cursor(
        #[case] codec: Codec,
    ) {
        let bound = gathered(codec);
        let decode = tiled_decode(codec).expect("described");

        let knobs = EmitKnobs::default().with_coord_index32(false);
        let block = lowered_tiled_block(
            &bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &[0, 1],
            &knobs,
        )
        .unwrap_or_else(|rejection| panic!("{codec:?} experts at prefill width: {rejection:?}"));
        let source = emit_with_knobs(
            &bound,
            NumericPolicy::bit_exact().with_input_rounding(true),
            &knobs,
        )
        .expect("grouped kernel emits")
        .source;
        assert_eq!(
            block.gathered,
            Some(ExpertGather {
                slot: 0,
                route_flat: true,
                compacted: crate::sized::GROUPED_GEMM_ROUTE_COMPACTED
            })
        );
        assert_eq!(block.codec, codec);
        assert!(
            source.contains(&format!("{};", decode.call("w_blk", "w_pos", "w_regs"))),
            "{codec:?}:\n{source}"
        );
        assert!(
            source.contains(&*decode.msl(default_dequant_target())),
            "{codec:?}: its description's msl is spliced"
        );
        assert!(
            source.contains("device const uchar *weight_bytes = (device const uchar *)in0;"),
            "{codec:?}:\n{source}"
        );
        assert!(
            source.contains("long w_elem = u.operand_base[0] + grouped_expert_base"),
            "{codec:?}:\n{source}"
        );
        assert!(source.contains("half w_regs[16];"), "{codec:?}:\n{source}");
        let advance_is_block = GROUPED_TILE_DEPTH.is_multiple_of(decode.block_elements);
        assert_eq!(
            source.contains("w_pos += 32u;"),
            !advance_is_block,
            "{codec:?}: the slot moves exactly when the block is wider than the K step:\n{source}"
        );
    }

    #[test]
    fn the_grouped_kernel_no_longer_hard_codes_a_q8_0_block() {
        let bound = gathered(Codec::Q6K);

        let source = emit(&bound, NumericPolicy::default())
            .expect("grouped kernel emits")
            .source;

        assert!(!source.contains("packed_char4 *levels"), "{source}");
        assert!(!source.contains("w_blk += 34"), "{source}");
        assert!(
            source.contains("if (w_pos >= 256u) { w_pos -= 256u; w_blk += 210u; }"),
            "{source}"
        );
    }
}

#[cfg(all(feature = "metal", feature = "metal-q4_0-native"))]
fn trimmed_line_above(source: &str, needle: &str, lines_up: usize) -> String {
    let lines: Vec<&str> = source.lines().collect();
    let index = lines
        .iter()
        .position(|line| line.contains(needle))
        .unwrap_or_else(|| panic!("`{needle}` not found:\n{source}"));
    lines[index - lines_up].trim().to_string()
}

/// One decode token against a `Q6_K` weight takes the single-activation
/// row-blocked body, whose row count is the codec's own build-time axis
/// (`[packed_row_block] q6k_rows`): the accumulator array, the group base and
/// the launch geometry must all follow that one value.
#[test]
fn q6k_single_token_matvec_folds_the_configured_rows_per_simdgroup() {
    let rows = crate::sized::PACKED_ROWS_PER_GROUP_Q6K;
    let bound = matmul_op(1, 512, 8);
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q6K);

    assert_eq!(default_packed_rows(&Codec::Q6K), Some(rows));
    assert!(
        packed_row_block_lowered(&bound, &EmitKnobs::default()).is_some(),
        "fixture must take the row-blocked path"
    );
    let source = emit(&bound, NumericPolicy::default())
        .expect("emits")
        .source;
    assert!(source.contains(&format!("float sumf[{rows}];")), "{source}");
    assert!(
        source.contains(&format!("long group_first = output_index * {rows};")),
        "{source}"
    );
    let block = packed_row_block_lowered(&bound, &EmitKnobs::default())
        .expect("fixture must take the row-blocked path");
    let lowered_bound = lowered(&bound, NumericPolicy::default(), &EmitKnobs::default());
    let (groups, split) = packed_row_dispatch(&lowered_bound, &block)
        .expect("a lowered packed-row op records its rows");
    let base_simdgroups = 8u64.div_ceil(rows as u64);
    assert_eq!((groups, split), (base_simdgroups, 1));
    assert_split_k_combine_rendered(&source);
}

/// ggml marks every row, lane and nibble loop of its matvec bodies
/// `FOR_UNROLL`; a loop left rolled makes `sumf`, `yl` and `blk_ptr` runtime
/// indexed private arrays. The same loops in the ported bodies carry the full
/// unroll pragma on the line above, for both codecs the decode graph's
/// 12288-wide and head matvecs use.
#[cfg(all(feature = "metal", feature = "metal-q4_0-native"))]
#[test]
fn ported_matvec_bodies_unroll_their_row_and_lane_loops_fully() {
    for codec in [Codec::Q4_0, Codec::Q6K] {
        let bound = matmul_op(1, 512, 8);
        let weight_node = bound.operands()[0].0;
        let bound = reading_packed(bound, weight_node, codec);
        let source = emit(&bound, NumericPolicy::default())
            .expect("emits")
            .source;
        let rows_loop = "device const uchar *blk = blk_ptr[q];";
        assert!(
            trimmed_line_above(&source, rows_loop, 1).starts_with("for (int q = 0; q <"),
            "{codec:?}: the row loop opens one line above its first statement\n{source}"
        );
        assert_eq!(
            trimmed_line_above(&source, rows_loop, 2),
            FULL_UNROLL,
            "{codec:?}: the row loop is unrolled\n{source}"
        );
        assert_eq!(
            trimmed_line_above(&source, "blk_ptr[q] = in", 2),
            FULL_UNROLL,
            "{codec:?}: the block pointer setup is unrolled\n{source}"
        );
        assert_eq!(
            trimmed_line_above(&source, "blk_ptr[q] += blk_step; }", 1),
            FULL_UNROLL,
            "{codec:?}: the block pointer advance is unrolled\n{source}"
        );
    }
}

#[cfg(feature = "metal-grouped-gemm")]
mod expert_grouped_route_segments {
    use super::*;

    const EXPERTS: usize = 32;
    const SELECTED: usize = 8;
    const SEQUENCE: usize = 1000;
    const HIDDEN: usize = 64;
    const TILE_TOKENS: usize = GROUPED_TILE_TOKENS as usize;

    type ThreadgroupWork = Vec<(usize, usize, Vec<usize>)>;

    fn next_unit(state: &mut u64) -> f32 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = *state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^= mixed >> 31;
        (mixed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }

    fn top_k_route() -> Vec<usize> {
        let mut state = 0x5EED_0FC0_DEAD_BEEFu64;
        let router: Vec<f32> = (0..EXPERTS * HIDDEN)
            .map(|_| next_unit(&mut state))
            .collect();
        let bias: Vec<f32> = (0..EXPERTS)
            .map(|expert| 1.5 / ((expert + 1) as f32).powf(0.8))
            .collect();
        let mut route = Vec::with_capacity(SEQUENCE * SELECTED);
        for _ in 0..SEQUENCE {
            let activation: Vec<f32> = (0..HIDDEN).map(|_| next_unit(&mut state)).collect();
            let mut logits: Vec<(usize, f32)> = (0..EXPERTS)
                .map(|expert| {
                    let weights = &router[expert * HIDDEN..(expert + 1) * HIDDEN];
                    let dot: f32 = weights
                        .iter()
                        .zip(&activation)
                        .map(|(weight, value)| weight * value)
                        .sum();
                    (expert, dot + bias[expert])
                })
                .collect();
            logits.sort_by(|left, right| right.1.total_cmp(&left.1).then(left.0.cmp(&right.0)));
            route.extend(logits.iter().take(SELECTED).map(|&(expert, _)| expert));
        }
        route
    }

    fn segment_bounds(route_length: usize, segments: usize, segment: usize) -> (usize, usize) {
        let length = route_length.div_ceil(segments);
        let begin = segment * length;
        (begin, route_length.min(begin + length))
    }

    fn threadgroup_work(route: &[usize], segments: usize) -> ThreadgroupWork {
        let mut work = Vec::new();
        for expert in 0..EXPERTS {
            for segment in 0..segments {
                let (begin, end) = segment_bounds(route.len(), segments, segment);
                let matched: Vec<usize> = (begin..end)
                    .filter(|&token| route[token] == expert)
                    .collect();
                work.extend(
                    matched
                        .chunks(TILE_TOKENS)
                        .map(|tile| (expert, segment, tile.to_vec())),
                );
            }
        }
        work
    }

    fn assignments(route: &[usize]) -> Vec<(usize, usize)> {
        let mut pairs: Vec<(usize, usize)> = route
            .iter()
            .enumerate()
            .map(|(token, &expert)| (expert, token))
            .collect();
        pairs.sort_unstable();
        pairs
    }

    fn counts(route: &[usize]) -> Vec<usize> {
        let mut counts = vec![0usize; EXPERTS];
        route.iter().for_each(|&expert| counts[expert] += 1);
        counts
    }

    const EMBEDDING: u32 = 128;
    const EXPERT_HIDDEN: u32 = 64;

    type CompactionKey = (NodeId, i64, i64, u64, u64);

    fn compaction_keys(layers: u32) -> Vec<CompactionKey> {
        let bound = stacked_moe_layers(
            layers,
            SEQUENCE as u32,
            EXPERTS as u32,
            SELECTED as u32,
            EMBEDDING,
            EXPERT_HIDDEN,
        );
        bound
            .iter()
            .filter_map(|op| route_compaction_key(op, &EmitKnobs::default()))
            .collect()
    }

    #[test]
    fn shared_route_gate_up_and_down_of_one_layer_have_the_same_compaction_key() {
        let keys = compaction_keys(1);

        assert_eq!(
            keys.len(),
            3,
            "gate, up and down each take the compacted route: {keys:?}"
        );
        assert_eq!(keys.iter().collect::<BTreeSet<_>>().len(), 1, "{keys:?}");
    }

    #[test]
    fn shared_route_key_names_the_flat_route_length_and_the_expert_count() {
        let keys = compaction_keys(1);

        let (_, base, stride, tokens, experts) = keys[0];

        assert_eq!(tokens, (SEQUENCE * SELECTED) as u64);
        assert_eq!(experts, EXPERTS as u64);
        assert_eq!((base, stride), (0, 1));
    }

    #[test]
    fn shared_route_two_layers_route_through_two_distinct_keys_three_ops_each() {
        let keys = compaction_keys(2);

        let distinct: BTreeSet<_> = keys.iter().collect();

        assert_eq!(keys.len(), 6, "{keys:?}");
        assert_eq!(distinct.len(), 2, "{keys:?}");
        assert!(
            distinct
                .iter()
                .all(|key| keys.iter().filter(|candidate| candidate == key).count() == 3)
        );
    }

    #[test]
    fn shared_route_a_key_exists_exactly_where_a_prepass_does() {
        let bound = stacked_moe_layers(
            1,
            SEQUENCE as u32,
            EXPERTS as u32,
            SELECTED as u32,
            EMBEDDING,
            EXPERT_HIDDEN,
        );

        let with_prepass = bound
            .iter()
            .filter(|op| route_prepass_active(op, &EmitKnobs::default()))
            .count();
        let with_key = bound
            .iter()
            .filter(|op| route_compaction_key(op, &EmitKnobs::default()).is_some())
            .count();

        assert_eq!(with_prepass, 3);
        assert_eq!(with_key, with_prepass);
    }

    fn tail_ops(sequence: usize) -> Vec<BoundOp> {
        stacked_moe_layers(
            1,
            sequence as u32,
            EXPERTS as u32,
            SELECTED as u32,
            EMBEDDING,
            EXPERT_HIDDEN,
        )
    }

    #[test]
    fn two_token_counts_share_one_pipeline_key_and_byte_identical_source() {
        let policy = NumericPolicy::default();
        let full = tail_ops(512);
        let tail = tail_ops(485);
        let knobs = EmitKnobs::default();
        let mut compared = 0_usize;

        for (full_op, tail_op) in full.iter().zip(&tail) {
            if route_compaction_key(full_op, &knobs).is_none() {
                continue;
            }
            let full_key = kernel_cache_key(full_op, policy).expect("key");
            let tail_key = kernel_cache_key(tail_op, policy).expect("key");
            assert_eq!(full_key, tail_key, "token count must not key the pipeline");
            let full_source = emit(full_op, policy).expect("emits").source;
            let tail_source = emit(tail_op, policy).expect("emits").source;
            assert_eq!(full_source, tail_source, "main kernel source");
            let full_prepass = route_prepass(full_op, policy, &knobs)
                .expect("prepass")
                .expect("active");
            let tail_prepass = route_prepass(tail_op, policy, &knobs)
                .expect("prepass")
                .expect("active");
            assert_eq!(
                full_prepass.0[0].source, tail_prepass.0[0].source,
                "prepass source"
            );
            compared += 1;
        }

        assert_eq!(compared, 3, "gate, up and down of one layer");
    }

    #[test]
    fn the_compaction_sharing_identity_still_names_the_token_count() {
        let knobs = EmitKnobs::default();
        let full = tail_ops(512);
        let tail = tail_ops(485);

        let keys = |ops: &[BoundOp]| -> Vec<u64> {
            ops.iter()
                .filter_map(|op| route_compaction_key(op, &knobs))
                .map(|key| key.3)
                .collect()
        };

        assert_eq!(keys(&full), vec![512 * SELECTED as u64; 3]);
        assert_eq!(keys(&tail), vec![485 * SELECTED as u64; 3]);
    }
    #[test]
    fn the_top_k_fixture_is_a_skewed_32_expert_8_selected_route_over_1000_tokens() {
        let route = top_k_route();

        let counts = counts(&route);

        assert_eq!(route.len(), SEQUENCE * SELECTED);
        assert_eq!(counts.iter().sum::<usize>(), SEQUENCE * SELECTED);
        let mean = SEQUENCE * SELECTED / EXPERTS;
        assert!(
            counts.iter().copied().max().unwrap_or(0) >= 2 * mean,
            "{counts:?}"
        );
        assert!(
            counts.iter().copied().max().unwrap_or(0)
                >= 5 * counts.iter().copied().min().unwrap_or(0),
            "{counts:?}"
        );
    }

    #[proxima::test]
    #[case::one_segment(1)]
    #[case::two_segments(2)]
    #[case::four_segments(4)]
    #[case::eight_segments(8)]
    #[case::sixteen_segments(16)]
    #[case::the_sized_default(crate::sized::GROUPED_GEMM_ROUTE_SEGMENTS as usize)]
    async fn the_segment_work_lists_cover_every_assigned_token_exactly_once(
        #[case] segments: usize,
    ) {
        let route = top_k_route();

        let work = threadgroup_work(&route, segments);

        let mut covered: Vec<(usize, usize)> = work
            .iter()
            .flat_map(|(expert, _, tokens)| tokens.iter().map(move |&token| (*expert, token)))
            .collect();
        covered.sort_unstable();
        assert_eq!(covered, assignments(&route));
    }

    #[proxima::test]
    #[case::two_segments(2)]
    #[case::eight_segments(8)]
    async fn a_tile_is_at_most_one_tile_of_ascending_tokens_inside_its_segment(
        #[case] segments: usize,
    ) {
        let route = top_k_route();

        let work = threadgroup_work(&route, segments);

        for (expert, segment, tokens) in &work {
            let (begin, end) = segment_bounds(route.len(), segments, *segment);
            assert!(tokens.len() <= TILE_TOKENS && !tokens.is_empty());
            assert!(tokens.windows(2).all(|pair| pair[0] < pair[1]));
            assert!(
                tokens
                    .iter()
                    .all(|&token| (begin..end).contains(&token) && route[token] == *expert)
            );
        }
    }

    #[proxima::test]
    #[case::two_segments(2)]
    #[case::eight_segments(8)]
    async fn the_segments_of_one_expert_load_the_route_once_between_them(#[case] segments: usize) {
        let route_length = SEQUENCE * SELECTED;

        let loaded: usize = (0..segments)
            .map(|segment| {
                let (begin, end) = segment_bounds(route_length, segments, segment);
                end - begin
            })
            .sum();

        assert_eq!(loaded, route_length);
        assert!(segment_bounds(route_length, segments, 0).1 <= route_length.div_ceil(segments));
    }

    #[test]
    fn the_rendered_kernel_scans_only_its_route_segment_and_runs_every_tile_of_it() {
        let bound = gathered_matmul_op(300, 8, 192, 512);
        let bound = reading_packed(bound.clone(), bound.operands()[0].0, Codec::Q8_0);
        let segments = crate::sized::GROUPED_GEMM_ROUTE_SEGMENTS;

        let source = emit(&bound, NumericPolicy::default())
            .expect("grouped kernel emits")
            .source;

        if crate::sized::GROUPED_GEMM_ROUTE_COMPACTED {
            assert!(!source.contains("segment_length"), "{source}");
            return;
        }
        let length =
            format!("long segment_length = (token_extent + {segments}l - 1l) / {segments}l;");
        assert!(source.contains(&length), "{length} missing from {source}");
        assert!(
            source.contains("long segment_begin = route_segment * segment_length;"),
            "{source}"
        );
        assert!(
            source
                .contains("long segment_end = min(token_extent, segment_begin + segment_length);"),
            "{source}"
        );
        assert!(
            source.contains("long scan_base = segment_begin;"),
            "{source}"
        );
        assert!(source.contains("scan_base < segment_end"), "{source}");
        assert!(!source.contains("scan_base < token_extent"), "{source}");
        assert!(!source.contains("tile_ordinal"), "{source}");
    }

    #[test]
    fn the_per_token_accumulation_order_is_the_unchanged_k_loop_and_multiply_accumulate() {
        let bound = gathered_matmul_op(300, 8, 192, 512);
        let bound = reading_packed(bound.clone(), bound.operands()[0].0, Codec::Q8_0);

        let source = emit_with_knobs(
            &bound,
            NumericPolicy::default(),
            &EmitKnobs::default().with_coord_index32(false),
        )
        .expect("grouped kernel emits")
        .source;

        let k_loop =
            format!("for (long k0 = 0; k0 < u.reduction_total; k0 += {GROUPED_TILE_DEPTH})");
        assert_eq!(source.matches(&k_loop).count(), 1, "{source}");
        let accumulate = "simdgroup_multiply_accumulate(acc[i], mb[i / 4], ma[i % 4], acc[i])";
        assert_eq!(source.matches(accumulate).count(), 1, "{source}");
    }

    fn expert_counts(route: &[usize]) -> Vec<u32> {
        let mut counts = vec![0u32; EXPERTS];
        route.iter().for_each(|&expert| counts[expert] += 1);
        counts
    }

    fn exclusive_offsets(counts: &[u32]) -> Vec<u32> {
        counts
            .iter()
            .scan(0u32, |running, &count| {
                let offset = *running;
                *running += count;
                Some(offset)
            })
            .collect()
    }

    fn expert_major_list(route: &[usize], offsets: &[u32]) -> Vec<u32> {
        let mut list = vec![u32::MAX; route.len()];
        let mut placed = [0u32; EXPERTS];
        for (token, &expert) in route.iter().enumerate() {
            list[(offsets[expert] + placed[expert]) as usize] = token as u32;
            placed[expert] += 1;
        }
        list
    }

    fn tile_location(counts: &[u32], tile_index: usize) -> Option<(usize, usize)> {
        let mut tile_base = 0usize;
        for (expert, &count) in counts.iter().enumerate() {
            let tiles = (count as usize).div_ceil(TILE_TOKENS);
            if tile_index < tile_base + tiles {
                return Some((expert, tile_index - tile_base));
            }
            tile_base += tiles;
        }
        None
    }

    fn tile_upper_bound(route_length: usize) -> usize {
        route_length.div_ceil(TILE_TOKENS) + EXPERTS
    }

    #[test]
    fn the_compacted_route_holds_every_assignment_once_expert_major_and_ascending() {
        let route = top_k_route();

        let counts = expert_counts(&route);
        let offsets = exclusive_offsets(&counts);
        let list = expert_major_list(&route, &offsets);

        assert_eq!(counts.iter().sum::<u32>() as usize, route.len());
        let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(route.len());
        for expert in 0..EXPERTS {
            let span = offsets[expert] as usize..(offsets[expert] + counts[expert]) as usize;
            assert!(
                list[span.clone()].windows(2).all(|pair| pair[0] < pair[1]),
                "expert {expert} not ascending"
            );
            pairs.extend(list[span].iter().map(|&token| (expert, token as usize)));
        }
        assert_eq!(pairs, assignments(&route));
    }

    #[test]
    fn every_realized_tile_is_located_once_and_the_tiles_cover_each_token_once() {
        let route = top_k_route();
        let counts = expert_counts(&route);
        let offsets = exclusive_offsets(&counts);
        let list = expert_major_list(&route, &offsets);
        let realized: usize = counts
            .iter()
            .map(|&count| (count as usize).div_ceil(TILE_TOKENS))
            .sum();

        let mut located = Vec::new();
        let mut covered = Vec::new();
        for tile_index in 0..realized {
            let (expert, local) =
                tile_location(&counts, tile_index).expect("a realized tile has an expert");
            let start = offsets[expert] as usize + local * TILE_TOKENS;
            let tokens = (counts[expert] as usize - local * TILE_TOKENS).min(TILE_TOKENS);
            located.push((expert, local));
            covered.extend(
                list[start..start + tokens]
                    .iter()
                    .map(|&token| (expert, token as usize)),
            );
        }

        let mut distinct = located.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), realized);
        covered.sort_unstable();
        assert_eq!(covered, assignments(&route));
    }

    #[test]
    fn tiles_past_the_realized_total_find_no_expert_and_the_launch_covers_the_realized_ones() {
        let route = top_k_route();
        let counts = expert_counts(&route);
        let realized: usize = counts
            .iter()
            .map(|&count| (count as usize).div_ceil(TILE_TOKENS))
            .sum();
        let launched = tile_upper_bound(route.len());

        assert!(
            realized <= launched,
            "{realized} realized tiles against {launched} launched"
        );
        assert!(
            (realized..launched).all(|tile_index| tile_location(&counts, tile_index).is_none())
        );
        assert!((0..realized).all(|tile_index| tile_location(&counts, tile_index).is_some()));
    }

    #[test]
    fn a_heavy_expert_gets_proportionally_more_tiles_than_a_light_one() {
        let route = top_k_route();
        let counts = expert_counts(&route);
        let heaviest = counts
            .iter()
            .enumerate()
            .max_by_key(|(_, count)| **count)
            .map(|(expert, _)| expert)
            .unwrap_or(0);
        let lightest = counts
            .iter()
            .enumerate()
            .min_by_key(|(_, count)| **count)
            .map(|(expert, _)| expert)
            .unwrap_or(0);

        let tiles_of = |expert: usize| (counts[expert] as usize).div_ceil(TILE_TOKENS);

        assert_eq!(counts[heaviest], 885);
        assert_eq!(tiles_of(heaviest), 28);
        assert!(
            tiles_of(lightest) <= 4,
            "{} tiles for {} tokens",
            tiles_of(lightest),
            counts[lightest]
        );
    }

    #[test]
    fn the_route_prepass_and_the_locating_gemm_render_for_the_compacted_mode_only() {
        let [bound, adjacent] = [
            gathered_matmul_op(300, 8, 192, 512),
            gathered_matmul_op(301, 8, 192, 512),
        ]
        .map(|op| reading_packed_lowered(op.clone(), op.operands()[0].0, Codec::Q8_0));

        let production = NumericPolicy::bit_exact().with_input_rounding(true);
        let prepass =
            route_prepass(&bound, production, &EmitKnobs::default()).expect("prepass emits");
        let source = emit(&bound, production)
            .expect("grouped kernel emits")
            .source;

        let Some(([count, place], words)) = prepass else {
            assert!(!source.contains("route_compaction"), "{source}");
            return;
        };
        let threadgroups = grouped_prepass_threadgroups(300);
        assert_eq!(
            words as u64,
            GROUPED_ROUTE_HEADER_WORDS
                + 2 * 8
                + 300
                + 8
                + grouped_tile_upper_bound(300, 8)
                + threadgroups * 8
        );
        assert!(count.entry.ends_with("_route_prepass"), "{}", count.entry);
        assert!(
            place.entry.ends_with("_route_prepass_place"),
            "{}",
            place.entry
        );
        for pass in [&count, &place] {
            assert_eq!(pass.grid.depth, 1);
            assert_eq!(pass.grid.threadgroup_width, Some(1024));
            assert_eq!(pass.grid.threads, 1024 * threadgroups);
        }
        let main_slots = bindings(&bound).len();
        let compaction_slot = format!("device uint* route_compaction [[buffer({main_slots})]]");
        let reader_slot = format!("device const uint *route_compaction [[buffer({main_slots})]]");
        assert!(source.contains(&compaction_slot), "{source}");
        assert!(source.contains(&reader_slot), "{source}");
        assert!(
            source.contains("route_compaction[0] = running;"),
            "{source}"
        );
        assert!(
            source.contains("simd_prefix_exclusive_sum(hit)"),
            "{source}"
        );

        let (_, bound_grid) = kernel_dispatch_shape(
            &lowered(&bound, NumericPolicy::default(), &EmitKnobs::default()),
            NumericPolicy::default(),
            &EmitKnobs::default(),
        )
        .expect("first grouped shape has a grid");
        let (_, adjacent_grid) = kernel_dispatch_shape(
            &lowered(&adjacent, NumericPolicy::default(), &EmitKnobs::default()),
            NumericPolicy::default(),
            &EmitKnobs::default(),
        )
        .expect("adjacent grouped shape has a grid");
        assert_eq!(bound_grid, adjacent_grid);
        let knobs = EmitKnobs::default();
        let bound_key = kernel_cache_key_for_grid(
            &lowered(&bound, NumericPolicy::default(), &knobs),
            NumericPolicy::default(),
            &knobs,
            &bound_grid,
        )
        .expect("first grouped shape has a pipeline identity");
        let adjacent_key = kernel_cache_key_for_grid(
            &lowered(&adjacent, NumericPolicy::default(), &knobs),
            NumericPolicy::default(),
            &knobs,
            &adjacent_grid,
        )
        .expect("adjacent grouped shape has a pipeline identity");
        assert_eq!(
            bound_key, adjacent_key,
            "the token count is a uniform read, so it must not key the pipeline"
        );
    }

    #[test]
    fn the_locating_gemm_faults_when_the_prepass_total_does_not_match_the_route() {
        if !crate::sized::GROUPED_GEMM_ROUTE_COMPACTED {
            return;
        }
        let bound = gathered_matmul_op(300, 8, 192, 512);
        let bound = reading_packed(bound.clone(), bound.operands()[0].0, Codec::Q8_0);

        let source = emit_with_knobs(
            &bound,
            NumericPolicy::default(),
            &EmitKnobs::default().with_coord_index32(false),
        )
        .expect("grouped kernel emits")
        .source;

        assert!(
            source.contains("if (route_compaction[0] != (uint)token_extent) {"),
            "{source}"
        );
        assert!(
            source.contains(&format!("atomic_fetch_max_explicit(&fault[0], {ROUTE_COMPACTION_MISMATCH_FAULT}u, memory_order_relaxed);")),
            "{source}"
        );
        assert!(
            source.contains("route_compaction[tile_start_base + experts + (uint)tile_index]"),
            "{source}"
        );
        assert!(
            !source.contains("scan_expert < experts; ++scan_expert) {\n        uint expert_count"),
            "the locate step must index the tile table, not walk the per-expert counts: {source}"
        );
        let k_loop =
            format!("for (long k0 = 0; k0 < u.reduction_total; k0 += {GROUPED_TILE_DEPTH})");
        assert_eq!(source.matches(&k_loop).count(), 1, "{source}");
    }

    const SIMD_STEP: usize = 32;

    fn single_threadgroup_compaction(route: &[usize]) -> Vec<u32> {
        let counts = expert_counts(route);
        let offsets = exclusive_offsets(&counts);
        let mut words = vec![route.len() as u32];
        words.resize(GROUPED_ROUTE_HEADER_WORDS as usize, 0);
        words.extend(&counts);
        words.extend(&offsets);
        words.extend(expert_major_list(route, &offsets));
        words
    }

    fn chunk_of(route_length: usize, entries: usize, threadgroup: usize) -> std::ops::Range<usize> {
        let begin = threadgroup * entries;
        begin..route_length.min(begin + entries)
    }

    fn count_pass(route: &[usize], entries: usize) -> Vec<[u32; EXPERTS]> {
        (0..route.len().div_ceil(entries))
            .map(|threadgroup| {
                let mut row = [0u32; EXPERTS];
                route[chunk_of(route.len(), entries, threadgroup)]
                    .iter()
                    .for_each(|&expert| row[expert] += 1);
                row
            })
            .collect()
    }

    fn place_pass(route: &[usize], entries: usize, scratch: &[[u32; EXPERTS]]) -> Vec<u32> {
        let header = GROUPED_ROUTE_HEADER_WORDS as usize;
        let list_base = header + 2 * EXPERTS;
        let mut words = vec![0u32; list_base + route.len()];
        let totals: Vec<u32> = (0..EXPERTS)
            .map(|expert| scratch.iter().map(|row| row[expert]).sum())
            .collect();
        let offsets = exclusive_offsets(&totals);
        words[0] = route.len() as u32;
        words[header..header + EXPERTS].copy_from_slice(&totals);
        words[header + EXPERTS..list_base].copy_from_slice(&offsets);
        for threadgroup in 0..scratch.len() {
            let chunk = chunk_of(route.len(), entries, threadgroup);
            for expert in 0..EXPERTS {
                let before: u32 = scratch[..threadgroup].iter().map(|row| row[expert]).sum();
                let mut placed = 0u32;
                for step in chunk.clone().step_by(SIMD_STEP) {
                    let mut rank = 0u32;
                    let lanes = step..chunk.end.min(step + SIMD_STEP);
                    for (lane, &routed) in route[lanes].iter().enumerate() {
                        if routed == expert {
                            words
                                [list_base + (offsets[expert] + before + placed + rank) as usize] =
                                (step + lane) as u32;
                            rank += 1;
                        }
                    }
                    placed += rank;
                }
            }
        }
        words
    }

    fn two_pass_compaction(route: &[usize], entries: usize) -> Vec<u32> {
        let scratch = count_pass(route, entries);
        place_pass(route, entries, &scratch)
    }

    fn kernel_text<'source>(source: &'source str, entry: &str) -> &'source str {
        let start = source
            .find(&format!("kernel void {entry}("))
            .expect("the prepass kernel is in the source");
        let rest = &source[start + 1..];
        let end = rest
            .find("\nkernel void ")
            .map_or(source.len(), |next| start + 1 + next);
        &source[start..end]
    }

    #[test]
    fn the_two_pass_compaction_is_byte_equal_to_the_single_threadgroup_one_for_every_chunking() {
        let route = top_k_route();
        let reference = single_threadgroup_compaction(&route);
        let cases = [
            (1usize, 8000usize),
            (2, 4000),
            (4, 2016),
            (8, 1024),
            (16, 512),
            (32, 256),
            (36, 224),
            (84, 96),
        ];

        for (threadgroups, entries) in cases {
            let compaction = two_pass_compaction(&route, entries);

            assert_eq!(
                route.len().div_ceil(entries),
                threadgroups,
                "{entries} entries per threadgroup"
            );
            assert_eq!(
                compaction, reference,
                "{threadgroups} threadgroups of {entries} entries"
            );
        }
    }

    #[test]
    fn a_chunking_that_does_not_divide_the_route_still_places_every_assignment_once() {
        let route = top_k_route();
        let entries = 224;
        assert_ne!(route.len() % entries, 0);

        let compaction = two_pass_compaction(&route, entries);

        let mut seen = compaction[GROUPED_ROUTE_HEADER_WORDS as usize + 2 * EXPERTS..].to_vec();
        seen.sort_unstable();
        assert!(seen.iter().copied().eq(0..route.len() as u32));
    }

    #[test]
    fn the_partial_count_rows_sum_to_the_expert_counts_and_each_row_to_its_chunk() {
        let route = top_k_route();
        let entries = 256;

        let scratch = count_pass(&route, entries);

        assert_eq!(scratch.len(), 32);
        for (threadgroup, row) in scratch.iter().enumerate() {
            assert_eq!(
                row.iter().sum::<u32>() as usize,
                chunk_of(route.len(), entries, threadgroup).len()
            );
        }
        let totals: Vec<u32> = (0..EXPERTS)
            .map(|expert| scratch.iter().map(|row| row[expert]).sum())
            .collect();
        assert_eq!(totals, expert_counts(&route));
    }

    #[test]
    fn the_compaction_buffer_grows_by_threadgroups_times_experts_words_after_the_list() {
        let entries = crate::sized::GROUPED_GEMM_PREPASS_ENTRIES;
        let threadgroups = 8000u64.div_ceil(entries);

        assert_eq!(grouped_prepass_threadgroups(8000), threadgroups);
        assert_eq!(grouped_prepass_threadgroups(0), 1);
        assert_eq!(grouped_prepass_threadgroups(entries), 1);
        assert_eq!(grouped_prepass_threadgroups(entries + 1), 2);
        assert_eq!(
            grouped_compaction_words(8000, 32),
            GROUPED_ROUTE_HEADER_WORDS
                + 2 * 32
                + 8000
                + 32
                + grouped_tile_upper_bound(8000, 32)
                + threadgroups * 32
        );
    }

    #[test]
    fn the_prepass_chunk_default_is_128_entries_and_whole_simd_steps() {
        let manifest = include_str!("../../omega-runtime.toml");

        assert!(
            manifest
                .lines()
                .any(|line| line.trim() == "prepass_entries = 128"),
            "{manifest}"
        );
        assert_eq!(
            crate::sized::GROUPED_GEMM_PREPASS_ENTRIES % SIMD_STEP as u64,
            0
        );
        if option_env!("OMEGA_GROUPED_GEMM_PREPASS_ENTRIES").is_none() {
            assert_eq!(crate::sized::GROUPED_GEMM_PREPASS_ENTRIES, 128);
            assert_eq!(grouped_prepass_threadgroups(8000), 63);
        }
    }

    #[test]
    fn the_count_pass_kernel_tallies_its_chunk_into_its_scratch_row_without_placing() {
        let bound = gathered_matmul_op(300, 8, 192, 512);
        let bound = reading_packed(bound.clone(), bound.operands()[0].0, Codec::Q8_0);
        let Some(([count, _], _)) =
            route_prepass(&bound, NumericPolicy::default(), &EmitKnobs::default())
                .expect("prepass emits")
        else {
            return;
        };
        let entries = crate::sized::GROUPED_GEMM_PREPASS_ENTRIES;

        let text = kernel_text(&count.source, &count.entry);

        assert!(
            text.contains(&format!("long chunk_begin = (long)tgid * {entries}l;")),
            "{text}"
        );
        assert!(text.contains("scan_base < chunk_end"), "{text}");
        assert!(text.contains("tally = simd_sum(tally);"), "{text}");
        assert!(
            text.contains("route_compaction[scratch_base + tgid * experts + scan_expert] = tally;"),
            "{text}"
        );
        assert!(text.contains("atomic_fetch_max_explicit(&fault["), "{text}");
        assert!(!text.contains("simd_prefix_exclusive_sum"), "{text}");
        assert!(!text.contains("(uint)entry_token; }"), "{text}");
        assert!(!text.contains("atomic_fetch_add"), "{text}");
    }

    #[test]
    fn the_place_pass_kernel_prefixes_the_scratch_and_places_in_ascending_route_order() {
        let bound = gathered_matmul_op(300, 8, 192, 512);
        let bound = reading_packed(bound.clone(), bound.operands()[0].0, Codec::Q8_0);
        let Some(([_, place], _)) =
            route_prepass(&bound, NumericPolicy::default(), &EmitKnobs::default())
                .expect("prepass emits")
        else {
            return;
        };

        let text = kernel_text(&place.source, &place.entry);

        assert!(
            text.contains("uint tgcount [[threadgroups_per_grid]]"),
            "{text}"
        );
        assert!(
            text.contains("for (uint row = tiisg; row < tgcount; row += 32u)"),
            "{text}"
        );
        assert!(
            text.contains("before += (row < tgid) ? partial : 0u;"),
            "{text}"
        );
        assert!(
            text.contains("expert_base_tg[expert] = running + expert_before_tg[expert];"),
            "{text}"
        );
        assert!(
            text.contains("if (tgid == 0u) {\n            route_compaction[0] = running;"),
            "{text}"
        );
        assert!(
            text.contains("uint rank = simd_prefix_exclusive_sum(hit);"),
            "{text}"
        );
        assert!(
            text.contains("route_compaction[list_base + expert_base_tg[scan_expert] + placed + rank] = (uint)entry_token;"),
            "{text}"
        );
        assert!(text.contains("placed += simd_sum(hit);"), "{text}");
        assert!(!text.contains("atomic_fetch"), "{text}");
    }
}

/// The raw vector copy staging emits when the stored weight layout is the tile layout.
#[cfg(feature = "metal-tiled-gemm")]
const IDENTITY_WEIGHT_COPY: &str = "((threadgroup uint4 *)(weight_tile + w_row * ";

#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn dense_bf16_weight_read_parenthesizes_the_compound_offset() {
    let bound = dense_batched_score_shaped_op(TILED_ADMITTED_TOKENS, 5, TILED_ADMITTED_BATCH, 16);
    let first = bound.operands()[0].0;
    let bound = reading_packed(bound.clone(), first, Codec::BFloat16);

    let kernel = temp_env::with_var("PROXIMA_TILED_GEMM_DENSE", None::<&str>, || {
        emit(
            &bound,
            NumericPolicy::llama_relaxed().with_input_rounding(true),
        )
        .expect("bf16 dense weight emits")
    });

    assert!(
        kernel.source.contains(IDENTITY_WEIGHT_COPY) && !kernel.source.contains("uint4 w_vec["),
        "dense bf16 weights stage as a raw uint4 copy into the bf16 tile in the emitted fragment path\n{}",
        kernel.source,
    );
    assert!(!kernel.source.contains("bf16_element(in0"));
}

fn moe_top_k_op_with_weighting(
    expert_count: u64,
    top_k: u64,
    weighting: proxima_tensor::MoeWeighting,
) -> BoundOp {
    let layout = Layout {
        base: 0,
        strides: vec![expert_count as i64, 1].into(),
    };
    let nodes = |start: u32| {
        (0..top_k as u32)
            .map(|index| NodeId(start + index))
            .collect()
    };
    let mut operands = vec![(NodeId(1), layout.clone(), None, None)];
    if weighting.reads_weight_scores() {
        operands.push((NodeId(2), layout, None, None));
    }
    BoundOp::new(
        NodeId(100),
        DType::FLOAT32,
        vec![1],
        BoundOpKind::MoeTopK {
            operands,
            weighting,
            expert_count,
            top_k,
            routes: nodes(100),
            weights: nodes(200),
            weight_total: NodeId(300),
            stacked: None,
        },
    )
}

#[test]
fn moe_topk_selected_score_kernel_reads_unbiased_scores_and_shifts_every_later_slot() {
    use proxima_tensor::MoeWeighting;

    let selected = emit(
        &moe_top_k_op_with_weighting(256, 6, MoeWeighting::SelectedScore),
        NumericPolicy::default(),
    )
    .expect("a 256 expert sigmoid router emits");
    let shifted = emit(
        &moe_top_k_op_with_weighting(256, 6, MoeWeighting::ShiftedExponential),
        NumericPolicy::default(),
    )
    .expect("a 256 expert softmax router emits");

    assert!(
        selected
            .source
            .contains("device const float* weight_scores [[buffer(1)]]")
    );
    assert!(
        selected
            .source
            .contains("device float* route0 [[buffer(2)]]")
    );
    assert!(
        selected
            .source
            .contains("device float* extra0 [[buffer(4)]]")
    );
    assert!(
        selected
            .source
            .contains("simd_sum((masked == max_value) ? weight_score : 0.0)")
    );
    assert!(!selected.source.contains("exp(max_value - max0)"));
    assert!(
        shifted
            .source
            .contains("device float* route0 [[buffer(1)]]")
    );
    assert!(
        shifted
            .source
            .contains("device float* extra0 [[buffer(3)]]")
    );
    assert!(shifted.source.contains("exp(max_value - max0)"));
    assert!(!shifted.source.contains("weight_scores"));
    assert_ne!(
        selected.entry, shifted.entry,
        "the pipeline cache must key the two kernels apart"
    );
}

#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn a_dense_product_whose_tile_grid_cannot_occupy_the_device_stays_on_the_cooperative_kernel() {
    let decode_scores = dense_batched_score_shaped_op(96, 8, 4, 64);
    let BoundOpKind::Reduce {
        ref output_axes, ..
    } = decode_scores.kind
    else {
        panic!("dense fixture reduces")
    };

    let rejection = dense_block_with_reason(
        &decode_scores,
        &[None, None],
        NumericPolicy::llama_relaxed(),
        output_axes,
        &EmitKnobs::default(),
    )
    .err()
    .expect("96 positions pass the token minimum but 4 batches of one tile do not fill the grid");

    assert!(
        matches!(
            rejection,
            DenseBatchedGemmRejection::GridBelowMinimum { threadgroups, min_threadgroups }
                if threadgroups < min_threadgroups
                    && min_threadgroups == crate::sized::DENSE_TILED_MIN_THREADGROUPS
        ),
        "{rejection:?}"
    );
}

#[cfg(all(feature = "metal-tiled-gemm", feature = "metal-grouped-gemm"))]
#[test]
fn activation_staging_layout_renders_the_tile_type_in_every_gemm_schedule() {
    for (name, element, matrix) in [
        ("float16", "half", "simdgroup_half8x8"),
        ("bfloat16", "bfloat", "simdgroup_bfloat8x8"),
    ] {
        for (label, mml) in [("mm_layout", true), ("row_major", false)] {
            let (bound, weight_node) = real_shaped_tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
            let bound = reading_packed(bound, weight_node, Codec::Q4K);
            let knobs = EmitKnobs::default()
                .with_tiled_gemm_staging(FloatLayout::from_name(name))
                .with_tiled_gemm_mm_layout(mml);
            let source = emit_with_knobs(&bound, NumericPolicy::default(), &knobs)
                .expect("emits")
                .source;
            assert!(
                source.contains(&format!("threadgroup {element} *act_tile"))
                    || source.contains(&format!("threadgroup {element} act_tile[")),
                "{label} {name}: activation tile is {element}"
            );
            assert!(
                source.contains(matrix),
                "{label} {name}: matrix is {matrix}"
            );
            assert!(!source.contains("simdgroup_float8x8 mb"), "{label} {name}");
        }
        let bound = gathered_matmul_op(300, 8, 192, 512);
        let weight_node = bound.operands()[0].0;
        let bound = reading_packed(bound, weight_node, Codec::Q8_0);
        let knobs = EmitKnobs::default().with_tiled_gemm_staging(FloatLayout::from_name(name));
        let policy = NumericPolicy::bit_exact().with_input_rounding(true);
        let source = emit_with_knobs(&bound, policy, &knobs)
            .expect("emits")
            .source;
        assert!(
            source.contains(&format!("threadgroup {element} *act_tile")),
            "grouped {name}: activation tile is {element}"
        );
        assert!(
            source.contains(&format!("{matrix} mb[2]")),
            "grouped {name}"
        );
    }
}

#[cfg(all(
    feature = "metal",
    feature = "metal-tiled-gemm",
    feature = "metal-grouped-gemm",
    target_os = "macos"
))]
#[test]
fn staging_pipeline_compiles() {
    for name in ["float16", "bfloat16"] {
        let (bound, weight_node) = real_shaped_tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
        let bound = reading_packed(bound, weight_node, Codec::Q4K);
        let dense_knobs = EmitKnobs::default()
            .with_tiled_gemm_staging(FloatLayout::from_name(name))
            .with_tiled_gemm_mm_layout(true);
        let dense =
            emit_with_knobs(&bound, NumericPolicy::default(), &dense_knobs).expect("dense emits");
        super::layout_render_tests::compile_on_the_metal_compiler(&dense.source, &dense.entry);

        let bound = gathered_matmul_op(300, 8, 192, 512);
        let weight_node = bound.operands()[0].0;
        let bound = reading_packed(bound, weight_node, Codec::Q8_0);
        let grouped_knobs =
            EmitKnobs::default().with_tiled_gemm_staging(FloatLayout::from_name(name));
        let policy = NumericPolicy::bit_exact().with_input_rounding(true);
        let grouped = emit_with_knobs(&bound, policy, &grouped_knobs).expect("grouped emits");
        super::layout_render_tests::compile_on_the_metal_compiler(&grouped.source, &grouped.entry);
    }
}

#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn activation_staging_layout_changes_the_kernel_identity_only_off_binary32() {
    let (bound, weight_node) = real_shaped_tiled_gemm_op(TILED_ADMITTED_TOKENS, 256, 4);
    let bound = reading_packed(bound, weight_node, Codec::Q4K);
    let key = |staging: Option<&str>| {
        let layout = staging
            .and_then(FloatLayout::from_name)
            .filter(|layout| !layout.same_format(&FloatLayout::BF32));
        let knobs = EmitKnobs::default().with_tiled_gemm_staging(layout);
        kernel_cache_key_with_knobs(&bound, NumericPolicy::default(), &knobs)
            .expect("cache key derives")
    };
    let unset = key(None);
    assert_eq!(
        key(Some("float32")),
        unset,
        "binary32 keeps today's identity"
    );
    assert_ne!(key(Some("float16")), unset);
    assert_ne!(key(Some("float16")), key(Some("bfloat16")));
}

fn narrow_cache_form_op(form: &str, head_dim: u64) -> (BoundOp, NumericPolicy) {
    let (mut bound, policy) = match form {
        "static" => (cached_attention_op(), NumericPolicy::bit_exact()),
        "two_range_cached_bound" => {
            let mut bound = cached_attention_op_dynamic(0, 0);
            let BoundOpKind::CachedAttention {
                cached_key_rows,
                new_key_rows,
                ..
            } = &mut bound.kind
            else {
                unreachable!("cached_attention_op_dynamic always returns a CachedAttention kind");
            };
            *cached_key_rows = 48;
            *new_key_rows = 16;
            (bound, NumericPolicy::bit_exact())
        }
        "single_range_scalar_body" => (
            cached_attention_op_dynamic(32, 7),
            NumericPolicy::bit_exact(),
        ),
        "single_range_block_staged" => (
            cached_attention_op_dynamic(32, 7),
            NumericPolicy::llama_relaxed(),
        ),
        other => unreachable!("unknown form {other}"),
    };
    let BoundOpKind::CachedAttention {
        head_dim: bound_head_dim,
        rotary_dim,
        ..
    } = &mut bound.kind
    else {
        unreachable!("every fixture returns a CachedAttention kind");
    };
    *bound_head_dim = head_dim;
    *rotary_dim = head_dim;
    (lowered(&bound, policy, &EmitKnobs::default()), policy)
}

/// A scalar K/V cache is declared in its storage type on in2/in3/in6 and decoded by one helper
/// text per kernel in every non-split form, while the new-row operands in4/in5/in7 keep the
/// element type; the no-codec text carries no helper at all.
#[test]
fn every_generic_cached_attention_form_declares_a_narrow_cache_and_emits_the_helper_once() {
    let cases = [
        ("static", 4, Codec::Float16, "ushort"),
        ("two_range_cached_bound", 4, Codec::BFloat16, "ushort"),
        ("single_range_scalar_body", 4, Codec::Float16, "ushort"),
        ("single_range_block_staged", 8, Codec::BFloat16, "ushort"),
        ("single_range_block_staged", 32, Codec::Float16, "ushort"),
        ("static", 4, Codec::BFloat8, "uchar"),
    ];
    let mut checked = 0_usize;
    for (form, head_dim, codec, storage) in cases {
        let (bound, policy) = narrow_cache_form_op(form, head_dim);
        let source =
            render_cached_attention(&bound, "entry", policy, Some(codec)).unwrap_or_else(|error| {
                panic!("{form} head_dim {head_dim} {codec:?} renders: {error:?}")
            });
        for operand in [2, 3, 6] {
            assert!(
                source.contains(&format!(
                    "device const {storage}* in{operand} [[buffer({operand})]]"
                )),
                "{form} {codec:?}: in{operand} must be declared in the storage type"
            );
        }
        for operand in [4, 5, 7] {
            assert!(
                source.contains(&format!(
                    "device const float* in{operand} [[buffer({operand})]]"
                )),
                "{form} {codec:?}: new-row in{operand} stays the element type"
            );
        }
        assert_eq!(
            source
                .matches("static inline float omega_kv_scalar_")
                .count(),
            1,
            "{form} {codec:?}: one scalar decode helper"
        );
        assert_eq!(
            source
                .matches("static inline float4 omega_kv_scalar_")
                .count(),
            1,
            "{form} {codec:?}: one x4 helper"
        );
        let (plain, plain_policy) = narrow_cache_form_op(form, head_dim);
        let plain_source = render_cached_attention(&plain, "entry", plain_policy, None)
            .expect("the plain cache renders");
        assert!(
            !plain_source.contains("omega_kv_scalar_"),
            "{form}: no codec means no helper"
        );
        checked += 1;
    }
    assert_eq!(checked, 6, "every form case ran");
}

/// A block K beside a scalar V is read by the decode split alone; the generic forms refuse it.
#[test]
fn a_block_key_cache_is_refused_by_the_generic_cached_attention_forms() {
    let (bound, policy) = narrow_cache_form_op("static", 4);
    let error = render_cached_attention_with_mma_selection(
        &bound,
        "entry",
        policy,
        (Some(Codec::Q4_0), Some(Codec::Float16)),
        AttentionMmaSelection::Legacy,
        AttentionRowSchedule::legacy(),
        None,
    )
    .expect_err("a block K beside a scalar V is not a generic-form cache");
    assert!(
        matches!(error, EmitError::CachedAttentionKvCodecNotSupported { .. }),
        "{error:?}"
    );
}

const QWEN25_KV_GROUPS: u32 = 2;
const QWEN25_QUERY_HEADS_PER_GROUP: u32 = 7;
const QWEN25_HEAD_DIM: u32 = 64;
const QWEN25_EMBED: u32 = 896;

/// qwen2.5's decode attention-output projection: iteration axes
/// `(token, kv group, query head, head dim, out row)` = `[1, 2, 7, 64, 896]`,
/// weight `[896, 2, 7, 64]` read through `(4, 1, 2, 3)`, activation
/// `[1, 2, 7, 64]` read through `(0, 1, 2, 3)`, output axes `[0, 4]`.
fn qwen25_attention_output_op() -> BoundOp {
    qwen25_attention_output_op_for_tokens(1)
}

fn qwen25_attention_output_op_for_tokens(tokens: u32) -> BoundOp {
    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![
                Extent::Static(QWEN25_EMBED),
                Extent::Static(QWEN25_KV_GROUPS),
                Extent::Static(QWEN25_QUERY_HEADS_PER_GROUP),
                Extent::Static(QWEN25_HEAD_DIM),
            ],
            name: None,
        },
    );
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![
                Extent::Static(tokens),
                Extent::Static(QWEN25_KV_GROUPS),
                Extent::Static(QWEN25_QUERY_HEADS_PER_GROUP),
                Extent::Static(QWEN25_HEAD_DIM),
            ],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (weight, IndexMap::Affine(map::projection(5, &[4, 1, 2, 3]))),
                (
                    activation,
                    IndexMap::Affine(map::projection(5, &[0, 1, 2, 3])),
                ),
            ],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(5, &[0, 1, 2, 3, 4])),
            out_map: IndexMap::Affine(map::projection(5, &[0, 4])),
            keep: Keep::Reduce,
            name: Some("qwen25_attn_output".into()),
        }),
    );
    let shapes = infer(&program, &[]).expect("qwen2.5 attention output infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("qwen2.5 attention output lowers")
    .into_iter()
    .next()
    .expect("one fused bound emitted")
}

#[test]
fn qwen25_q5_0_attention_output_row_block_outcome_is_pinned() {
    let bound = qwen25_attention_output_op();
    let weight_node = bound.operands()[0].0;
    let bound = reading_packed(bound, weight_node, Codec::Q5_0);
    let codecs = bound.operand_formats().collect::<Vec<_>>();

    for (index, operand) in bound.operands().iter().enumerate() {
        std::println!(
            "operand {index} base={} strides={:?}",
            operand.1.base,
            operand.1.strides
        );
    }
    std::println!("extents={:?}", bound.extents);
    let outcome = classify_packed_row_block(&bound, &codecs, &EmitKnobs::default());
    match &outcome {
        Ok(block) => std::println!(
            "outcome=Ok weight={} other={} reduce_dim={} codec={:?} token_axes={:?} feature_axes={:?}",
            block.weight,
            block.other,
            block.reduce_dim,
            block.codec,
            block.token_axes,
            block.feature_axes
        ),
        Err(rejection) => std::println!("outcome=Err({rejection:?})"),
    }
    assert_eq!(bound.extents.as_slice(), &[1, 2, 7, 64, 896]);
    assert_eq!(
        bound.operands()[0].1.strides.as_slice(),
        &[0, 448, 64, 1, 896]
    );
    assert_eq!(
        bound.operands()[1].1.strides.as_slice(),
        &[896, 448, 64, 1, 0]
    );
    let block =
        outcome.expect("both operands fold dims [1, 2, 3] contiguously into one 896 reduce");
    assert_eq!(
        (block.weight, block.other, block.reduce_dim, block.codec),
        (0, 1, 3, Codec::Q5_0)
    );
    assert_eq!(
        (block.token_axes.as_slice(), block.feature_axes.as_slice()),
        (&[0u16][..], &[4u16][..])
    );
}

#[proxima::test]
#[case::q5_0(Codec::Q5_0)]
#[case::q5_1(Codec::Q5_1)]
async fn block_codec_at_a_reduce_that_is_not_a_multiple_of_256_is_admitted_and_emits_the_plane_body(
    #[case] codec: Codec,
) {
    let bound = matmul_op_with_reduce(4, 896, 1, ScalarOp::Add);
    let bound = reading_packed(bound.clone(), bound.operands()[0].0, codec);

    let block = classify_packed_row_block(
        &bound,
        &bound.operand_formats().collect::<Vec<_>>(),
        &EmitKnobs::default(),
    )
    .expect("a unit-scale plane codec at reduce 896 is a whole number of 32-element blocks");
    let kernel = emit(&bound, NumericPolicy::default()).expect("the plane body renders");

    assert_eq!(block.codec, codec);
    assert!(
        kernel.source.contains("int blocks = (int)"),
        "{codec:?} renders the flat-block matvec"
    );
    assert!(
        kernel.source.contains("/ 32;"),
        "{codec:?} counts 32-element blocks, not 256-element spans"
    );
    assert!(
        kernel.source.contains("float d = "),
        "{codec:?} reads its scale once per block"
    );
}

#[proxima::test]
#[case::max_reduce(
    matmul_op_with_reduce(4, 896, 1, ScalarOp::Maximum),
    PackedRowBlockRejection::BlockBodyNotRendered
)]
#[case::three_tokens(
    qwen25_attention_output_op_for_tokens(3),
    PackedRowBlockRejection::MultiRowBodyMissing
)]
#[case::ragged_extent(matmul_op_with_reduce(4, 880, 1, ScalarOp::Add), PackedRowBlockRejection::ExtentNotBlockMultiple { extent: 880 })]
async fn block_codec_outside_the_plane_body_names_the_property_it_lacks(
    #[case] bound: BoundOp,
    #[case] expected: PackedRowBlockRejection,
) {
    let bound = reading_packed(bound.clone(), bound.operands()[0].0, Codec::Q5_0);

    assert_eq!(
        classify_packed_row_block(
            &bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &EmitKnobs::default()
        )
        .err(),
        Some(expected)
    );
}

#[cfg(feature = "metal")]
#[test]
fn iq3_s_plain_product_single_token_reduce_is_admitted_to_the_row_blocked_kernel() {
    let bound = matmul_op_with_reduce(4, 2048, 1, ScalarOp::Add);
    let bound = reading_packed(bound.clone(), bound.operands()[0].0, Codec::Iq3S);

    let block = classify_packed_row_block(
        &bound,
        &bound.operand_formats().collect::<Vec<_>>(),
        &EmitKnobs::default(),
    )
    .expect("a signed-grid level codec at a 256-multiple reduce is admitted");

    assert_eq!(block.codec, Codec::Iq3S);
}

#[test]
fn legacy_super_block_codecs_keep_their_256_extent_and_scalars_take_the_run_extent() {
    let facts = executes();
    let q2k = Codec::ALL
        .iter()
        .copied()
        .find(|codec| codec.debug_name() == Some("Q2K"))
        .expect("q2_k is a named format");
    for codec in [
        q2k,
        Codec::Q3K,
        Codec::Q4K,
        Codec::Q5K,
        Codec::Q6K,
        Codec::Q8_0,
        Codec::Q4_0,
        Codec::Fp6E3M2,
    ] {
        assert_eq!(
            row_block_extent_multiple(codec, &facts),
            Some(256),
            "{codec:?}"
        );
        assert_eq!(block_rendered_elements(codec, &facts), None, "{codec:?}");
    }
    for codec in [Codec::Q5_0, Codec::Q5_1, Codec::Q4_1] {
        assert_eq!(
            row_block_extent_multiple(codec, &facts),
            Some(32),
            "{codec:?}"
        );
    }
    for codec in [Codec::Float16, Codec::BFloat16] {
        assert_eq!(
            row_block_extent_multiple(codec, &facts),
            Some(crate::sized::PACKED_ROW_SCALAR_RUN),
            "{codec:?} is a scalar read in runs"
        );
    }
    for codec in [Codec::Bf8E5M2, Codec::BFloat8, Codec::Bf4E2M1] {
        assert_eq!(
            row_block_extent_multiple(codec, &facts),
            None,
            "{codec:?} has no run body yet"
        );
    }
}

#[proxima::test]
#[case::f16(
    Codec::Float16,
    "device const half *blk_ptr",
    "(float)blk[j] * acts[j]"
)]
#[case::bf16(
    Codec::BFloat16,
    "device const bfloat *blk_ptr",
    "(float)blk[j] * acts[j]"
)]
async fn scalar_weight_at_reduce_896_is_admitted_and_emits_the_run_body(
    #[case] codec: Codec,
    #[case] pointer: &str,
    #[case] term: &str,
) {
    let bound = matmul_op_with_reduce(4, 896, 1, ScalarOp::Add);
    let bound = reading_packed(bound.clone(), bound.operands()[0].0, codec);

    let block = classify_packed_row_block(
        &bound,
        &bound.operand_formats().collect::<Vec<_>>(),
        &EmitKnobs::default(),
    )
    .expect("a scalar at a run-multiple reduce is admitted");
    let kernel = emit(&bound, NumericPolicy::default()).expect("the scalar run body renders");

    assert_eq!(block.codec, codec);
    assert!(
        kernel.source.contains(pointer),
        "{codec:?} binds the run pointer as {pointer}"
    );
    assert!(
        kernel.source.contains(term),
        "{codec:?} folds value * act per term"
    );
    let tail = if EmitKnobs::from_env().packed_k_split > 1 {
        "partial_sums["
    } else {
        "reduced_row0"
    };
    assert!(
        kernel.source.contains(tail),
        "{codec:?} reduces through the row-blocked tail ({tail})"
    );
}

#[proxima::test]
#[case::max_reduce(
    matmul_op_with_reduce(4, 896, 1, ScalarOp::Maximum),
    PackedRowBlockRejection::BlockBodyNotRendered
)]
#[case::ragged_run(matmul_op_with_reduce(4, 900, 1, ScalarOp::Add), PackedRowBlockRejection::ExtentNotBlockMultiple { extent: 900 })]
async fn scalar_weight_outside_the_run_body_names_the_property_it_lacks(
    #[case] bound: BoundOp,
    #[case] expected: PackedRowBlockRejection,
) {
    let bound = reading_packed(bound.clone(), bound.operands()[0].0, Codec::Float16);

    assert_eq!(
        classify_packed_row_block(
            &bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            &EmitKnobs::default()
        )
        .err(),
        Some(expected)
    );
}

/// `Input(dtype) -> Elementwise(half, Identity)`, bound; the input's dtype is what varies.
fn identity_to_half_bound(input_dtype: DType) -> (BoundOp, NodeId) {
    let mut program = Vec::new();
    let source = append(
        &mut program,
        Op::Input {
            dtype: input_dtype,
            shape: vec![Extent::Static(9)],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT16,
            body: ScalarOp::Identity,
            operands: vec![(source, IndexMap::Affine(map::projection(1, &[0])))],
            name: None,
        },
    );
    let shapes = infer(&program, &[]).expect("identity infers");
    let bound = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("identity binds")
    .into_iter()
    .next()
    .expect("one bound op");
    (bound, source)
}

fn knobs_reading(node: NodeId, dtype: DType) -> EmitKnobs {
    EmitKnobs::default().with_operand_dtypes(BTreeMap::from([(node, dtype)]))
}

#[test]
fn an_f32_operand_of_a_half_identity_is_declared_float_and_converted_to_half() {
    let (bound, source_node) = identity_to_half_bound(DType::FLOAT32);
    let knobs = knobs_reading(source_node, DType::FLOAT32);
    let kernel = emit_with_knobs(&bound, NumericPolicy::default(), &knobs)
        .expect("a mixed-width identity emits");
    assert!(
        kernel.source.contains("device const float* in0"),
        "{}",
        kernel.source
    );
    assert!(
        kernel.source.contains("device half* out"),
        "{}",
        kernel.source
    );
    assert!(kernel.source.contains("(half)in0["), "{}", kernel.source);
}

#[test]
fn f32_in_half_out_and_half_in_half_out_get_different_kernel_keys() {
    let (bound, source_node) = identity_to_half_bound(DType::FLOAT32);
    let mixed = kernel_cache_key_with_knobs(
        &bound,
        NumericPolicy::default(),
        &knobs_reading(source_node, DType::FLOAT32),
    )
    .expect("mixed key");
    let uniform = kernel_cache_key_with_knobs(
        &bound,
        NumericPolicy::default(),
        &knobs_reading(source_node, DType::FLOAT16),
    )
    .expect("uniform key");
    assert_ne!(mixed, uniform);
}

/// The MoE router matmul as the flint prefill chunk binds it: extents `[tokens, reduce, features]`
/// with the reduce axis between the two output axes (`output_axes = [0, 2]`), activation
/// `[tokens, k]`, weight `[features, k]`.
#[cfg(feature = "metal-tiled-gemm")]
fn router_shaped_op(tokens: u32, k: u32, features: u32) -> (BoundOp, proxima_tensor::NodeId) {
    let mut program = Vec::new();
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(tokens), Extent::Static(k)],
            name: None,
        },
    );
    let weight = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(features), Extent::Static(k)],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (activation, IndexMap::Affine(map::projection(3, &[0, 1]))),
                (weight, IndexMap::Affine(map::projection(3, &[2, 1]))),
            ],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0, 2])),
            keep: Keep::Reduce,
            name: Some("router_shaped".into()),
        }),
    );
    let shapes = infer(&program, &[]).expect("router op infers");
    let bound = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("router op lowers")
    .into_iter()
    .next()
    .expect("one fused bound emitted");
    (bound, weight)
}

#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn router_bf16_weight_without_input_rounding_permission_takes_the_float_tile_mma() {
    let (bound, weight_node) = router_shaped_op(512, 2048, 256);
    let BoundOpKind::Reduce {
        ref output_axes, ..
    } = bound.kind
    else {
        panic!("router fixture reduces")
    };
    assert_eq!(
        bound.extents,
        vec![512, 2048, 256],
        "the flint chunk-4 router extents"
    );
    let serving_policy = NumericPolicy::llama_relaxed().with_epilogue_sources(true);
    assert!(
        !serving_policy.input_rounding,
        "the serving default grants no activation rounding"
    );

    for codecs in [[Some(Codec::BFloat16), None], [None, Some(Codec::BFloat16)]] {
        let block = dense_block_with_reason(
            &bound,
            &codecs,
            serving_policy,
            output_axes,
            &EmitKnobs::default(),
        )
        .expect("a bf16 weight with f32 activations admits without the rounding permission");
        assert_eq!(bound.extents[usize::from(block.feature_axes[0])], 256);
        assert_eq!(bound.extents[usize::from(block.token_axes[0])], 512);
    }

    let bound = reading_packed(bound, weight_node, Codec::BFloat16);
    let source = emit(&bound, serving_policy).expect("router emits").source;
    assert!(
        source.contains("simdgroup_multiply_accumulate"),
        "the router must take the MMA kernel"
    );
    assert!(
        source.contains("simdgroup_float8x8") && !source.contains("simdgroup_bfloat8x8"),
        "activations stay f32, so tiles are f32"
    );
    assert!(
        !source.contains("simd_sum("),
        "no cooperative reduce remains"
    );

    let rounded = emit(&bound, serving_policy.with_input_rounding(true))
        .expect("router emits")
        .source;
    assert!(
        rounded.contains("simdgroup_bfloat8x8"),
        "granting the permission selects bf16 tiles"
    );
}

/// The router under the default serving config (`dense_mma_input_layout = derived` grants bf16 input
/// rounding, so the tiles are `bfloat`): the weight is staged by all 128 threads as `uint4` runs
/// decoded in registers straight into the bf16 tile, and the activation is read as one `float2x4` and
/// converted with the scalar loop's own `bfloat(float)`; the guarded scalar reads stay as fallback.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn router_bf16_tile_stages_weights_and_activations_with_wide_loads() {
    let (bound, weight_node) = router_shaped_op(512, 2048, 256);
    let bound = reading_packed(bound, weight_node, Codec::BFloat16);
    let policy = NumericPolicy::llama_relaxed()
        .with_epilogue_sources(true)
        .with_input_rounding(true);
    let source = emit(&bound, policy).expect("router emits").source;

    assert!(
        source.contains("threadgroup bfloat weight_tile[")
            || source.contains("(threadgroup bfloat *)tg_shared"),
        "bf16 tiles\n{source}"
    );
    assert!(source.contains("simdgroup_bfloat8x8"), "{source}");
    assert!(
        source.contains("long w_row = tiitg / 2;"),
        "every thread stages a weight run\n{source}"
    );
    assert!(
        !source.contains("for (long w_row = tiitg; w_row < "),
        "no strided one-thread-per-row loop\n{source}"
    );
    assert!(
        source.contains(IDENTITY_WEIGHT_COPY),
        "a bf16 weight stored into a bf16 tile is a raw uint4 copy\n{source}"
    );
    assert!(
        !source.contains("uint4 w_vec["),
        "the identity copy decodes nothing\n{source}"
    );
    assert!(
        source.contains("= bfloat(w_regs[w_k]); }"),
        "the guarded scalar run still converts into the bf16 tile\n{source}"
    );
    assert!(source.contains("= bfloat(0.0f); }"), "{source}");
    assert!(
        source.contains("float2x4 a_value = *((device const float2x4 *)("),
        "the activation loads as one float2x4\n{source}"
    );
    assert!(
        source.contains(
            "*((threadgroup matrix<bfloat, 2, 4> *)a_dst) = matrix<bfloat, 2, 4>(a_value);"
        ),
        "one bf16 store as wide as the tile type times the lanes\n{source}"
    );
    let tile = TiledGemmTile::CONFIGURED;
    let act_tile_elems = tile.block_n * tile.block_k;
    let block_threads = (TILED_GEMM_NSG as u64) * SIMD_WIDTH;
    let scalar_stage = format!(
        "for (long idx = tiitg; idx < {act_tile_elems}; idx += {block_threads}) {{\n            long a_col = idx / {};",
        tile.block_k
    );
    assert!(
        !source.contains(&scalar_stage),
        "no strided scalar activation loop\n{source}"
    );
    if let Ok(dir) = std::env::var("PROXIMA_STAGE_DUMP_DIR") {
        std::fs::write(format!("{dir}/dense_router_bf16_stage.metal"), &source)
            .expect("writes the router MSL dump");
    }
}

/// One staging path for every stored weight format: a bf16, f16 or f32 weight takes the same
/// all-thread `uint4` run (the element codes' width sets the vector count) decoded in registers, and
/// the tile type follows the tile layout, not the weight format.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn dense_tile_staging_takes_the_same_wide_path_for_every_stored_weight_format() {
    {
        let (name, codec, vectors) = ("bf16", Some(Codec::BFloat16), "uint4 w_vec[2];");
        let (bound, weight_node) = router_shaped_op(512, 2048, 256);
        let bound = codec.map_or_else(
            || bound.clone(),
            |codec| reading_packed(bound.clone(), weight_node, codec),
        );
        let policy = NumericPolicy::llama_relaxed()
            .with_epilogue_sources(true)
            .with_input_rounding(true);
        let source = emit(&bound, policy).expect("router emits").source;
        assert!(
            source.contains("long w_row = tiitg / 2;"),
            "{name}\n{source}"
        );
        assert!(
            !source.contains(vectors),
            "{name}: a same-format weight decodes nothing\n{source}"
        );
        assert!(source.contains(IDENTITY_WEIGHT_COPY), "{name}\n{source}");
        assert!(
            !source.contains("for (long w_row = tiitg; w_row < "),
            "{name}\n{source}"
        );
    }

    let plain = dense_batched_score_shaped_op_with_operand_order(512, 256, 1, 2048, true);
    let source = emit_with_knobs(
        &plain,
        NumericPolicy::llama_relaxed(),
        &EmitKnobs::default().with_tiled_gemm_dense(true),
    )
    .expect("emits")
    .source;
    assert!(
        source.contains("w_row = tiitg / 2;") && !source.contains("uint4 w_vec["),
        "f32 stored weight\n{source}"
    );
    assert!(
        source.contains(IDENTITY_WEIGHT_COPY),
        "f32 stored weight\n{source}"
    );
    let score = dense_batched_score_shaped_op_with_operand_order(512, 256, 1, 2048, true);
    let score = reading_packed(score.clone(), score.operands()[1].0, Codec::Float16);
    let source = emit_with_knobs(
        &score,
        NumericPolicy::llama_relaxed(),
        &EmitKnobs::default().with_tiled_gemm_dense(true),
    )
    .expect("emits")
    .source;
    assert!(
        source.contains("w_row = tiitg / 2;") && source.contains("uint4 w_vec[2];"),
        "f16 stored weight\n{source}"
    );
    assert!(
        source.contains("w_vec[vec] = ((device const uint4 *)w_run)[vec];"),
        "f16 stored weight\n{source}"
    );
}

#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn decode_call_selects_the_word_twin_on_the_weight_alignment_flag_only_where_the_layout_proves_it()
{
    let words = tiled_decode(Codec::Iq4Xs).expect("iq4_xs has a tiled decode");
    let bytes_only = tiled_decode(Codec::Q5K).expect("q5_k has a tiled decode");

    let selected = words.call("blk", "slot", "out");

    assert!(words.has_word_variant());
    assert_eq!(
        selected,
        "(weight_words_aligned ? iq4_xs_dequant_half16_words(blk, slot, out) : iq4_xs_dequant_half16(blk, slot, out))"
    );
    assert!(
        words
            .word_aligned_flag_msl("weight_bytes")
            .contains("(ulong)weight_bytes) & 3ul) == 0ul")
    );
    assert!(!bytes_only.has_word_variant());
    assert!(bytes_only.word_aligned_flag_msl("weight_bytes").is_empty());
}

#[test]
fn uniform_expert_source_rewrites_the_scalar_read_of_every_descriptor_codec() {
    for codec in [Codec::Q2K, Codec::Q3K, Codec::Q4K, Codec::Q6K] {
        let spelling = codec_cache_key(codec);
        let knobs = EmitKnobs::default().with_packed_row_disable(vec![spelling.clone()]);
        let bound = gathered_matmul_op(2, 3, 4, 256);
        let weight_node = bound.operands()[0].0;
        let bound = reading_packed(bound, weight_node, codec);
        let kernel = emit_with_uniform_expert_source(
            &bound,
            NumericPolicy::default(),
            &knobs,
            weight_node,
            codec,
        )
        .expect("emits uniform expert source kernel");
        assert!(
            !kernel.source.contains(&format!("{spelling}_element(in0")),
            "{codec:?} kept a raw read of the stripped plan operand:\n{}",
            kernel.source
        );
        assert!(
            kernel.source.contains(&format!(
                "uniform_expert_element_from_offset_{spelling}(expert_payloads"
            )),
            "{codec:?} scalar read must fetch from the expert payload"
        );
    }
}

/// The router's dense k-loop is versioned: the fast-path predicates are hoisted once, uniform per
/// threadgroup, one unguarded loop covers whole `block_k` steps, and one guarded loop resumes at the
/// same `k0` for the slow steps and the ragged tail.
#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn router_dense_k_loop_is_versioned_on_hoisted_uniform_predicates() {
    let (bound, weight_node) = router_shaped_op(512, 2048, 256);
    let bound = reading_packed(bound, weight_node, Codec::BFloat16);
    let policy = NumericPolicy::llama_relaxed()
        .with_epilogue_sources(true)
        .with_input_rounding(true);
    let source = emit(&bound, policy).expect("router emits").source;

    let predicates = source
        .find("bool w_fast = ")
        .expect("weight predicate is hoisted");
    let fast_loop = source
        .find("if (w_fast && a_fast) {")
        .expect("the fast loop is selected once");
    let guarded_loop = source
        .find("    for (; k0 < u.reduction_total; k0 += 32) {")
        .expect("the guarded loop resumes at k0");
    assert!(
        predicates < fast_loop && fast_loop < guarded_loop,
        "{source}"
    );
    assert!(source.contains("bool a_fast = "), "{source}");
    assert!(
        source.contains("for (; k0 < k_full; k0 += 32) {"),
        "{source}"
    );
    assert_eq!(
        source.matches("for (int sub_k = 0;").count(),
        2,
        "the MMA renders once per loop\n{source}"
    );
    assert!(
        !source[fast_loop..guarded_loop].contains("k0 + w_part_k +"),
        "the fast loop carries no k guard"
    );
}

#[cfg(any(feature = "metal-tiled-gemm", feature = "metal-grouped-gemm"))]
mod tiled_gemm_kernel_text_pin {
    use super::*;

    const BLESS_ENV: &str = "PROXIMA_BLESS_TILED_GEMM_FIXTURES";

    fn fixture_path(name: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/tiled_gemm_kernels")
            .join(format!("{name}.msl"))
    }

    fn assert_pinned(name: &str, source: &str) {
        let path = fixture_path(name);
        if std::env::var_os(BLESS_ENV).is_some() {
            std::fs::create_dir_all(path.parent().expect("fixture has a directory"))
                .expect("fixture directory is writable");
            std::fs::write(&path, source).expect("fixture is writable");
        }
        let pinned = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("fixture {} is readable: {error}", path.display()));
        let first_difference = source
            .lines()
            .zip(pinned.lines())
            .position(|(got, want)| got != want);
        assert!(
            source == pinned,
            "{name}: first differing line {first_difference:?}, lengths {} vs {}",
            source.len(),
            pinned.len()
        );
    }

    /// The first codec of each decode class the tiled stager reads: the flat scalar array already
    /// in the dequant target, and one per block width, so no codec is named here.
    fn decode_classes() -> BTreeMap<String, Codec> {
        let target = default_dequant_target();
        let mut classes = BTreeMap::new();
        for codec in Codec::ALL {
            let Some(decode) = tiled_decode(codec) else {
                continue;
            };
            let class = match decode.source {
                DecodeSource::Scalar(stored) if stored.same_format(&target) => {
                    "scalar_weight".to_string()
                }
                DecodeSource::Scalar(_) => continue,
                _ => format!("block{}", decode.block_elements),
            };
            classes.entry(class).or_insert(codec);
        }
        classes
    }

    #[cfg(feature = "metal-tiled-gemm")]
    fn tiled_schedules() -> [(&'static str, EmitKnobs); 4] {
        [
            ("mm_layout", EmitKnobs::default()),
            ("reach64", EmitKnobs::default().with_coord_index32(false)),
            (
                "wide_staging",
                EmitKnobs::default().with_tiled_gemm_mm_layout(false),
            ),
            (
                "row_major_staging",
                EmitKnobs::default().with_tiled_gemm_wide_weight_stage(false),
            ),
        ]
    }

    #[cfg(feature = "metal-tiled-gemm")]
    #[test]
    fn the_tiled_kernel_text_is_pinned() {
        let (bound, weight_node) = real_shaped_tiled_gemm_op(TILED_ADMITTED_TOKENS, 1536, 128);
        let mut pinned = 0;
        for (class, codec) in decode_classes() {
            for (schedule, knobs) in tiled_schedules() {
                let bound = reading_packed(bound.clone(), weight_node, codec);
                let production = NumericPolicy::bit_exact().with_input_rounding(true);
                let source = emit_with_knobs(&bound, production, &knobs)
                    .expect("tiled kernel emits")
                    .source;
                assert!(
                    source.contains("weight_tile"),
                    "{class} {schedule} did not take the tiled path:\n{source}"
                );
                assert_pinned(&format!("{class}_{schedule}"), &source);
                pinned += 1;
            }
        }
        assert!(pinned > 0, "no decode class was pinned");
    }

    #[cfg(feature = "metal-tiled-gemm")]
    #[test]
    fn the_tiled_kernel_under_a_refusing_policy_stages_the_decoded_element_the_pins_do_not_cover() {
        let (bound, weight_node) = real_shaped_tiled_gemm_op(TILED_ADMITTED_TOKENS, 1536, 128);
        let granted = NumericPolicy::bit_exact().with_input_rounding(true);
        let refused = NumericPolicy::bit_exact();
        let operand = default_dequant_target();
        let (mut moved, mut kept) = (0, 0);
        for (class, codec) in decode_classes() {
            for (schedule, knobs) in tiled_schedules() {
                let bound = reading_packed(bound.clone(), weight_node, codec);
                let stage = match lowered(&bound, refused, &knobs).contraction_weight_stage {
                    Some(Codec::Scalar(layout)) => layout,
                    other => {
                        panic!("{class}: the refusing policy lowers a scalar stage, got {other:?}")
                    }
                };
                let signature = format!(
                    "thread {} *out",
                    layout_render::hardware_type(&stage).expect("the stage has a metal type")
                );
                let at_refused = emit_with_knobs(&bound, refused, &knobs)
                    .expect("refused kernel emits")
                    .source;
                let at_granted = emit_with_knobs(&bound, granted, &knobs)
                    .expect("granted kernel emits")
                    .source;
                assert!(
                    at_refused.contains(&signature),
                    "{class} {schedule}:\n{at_refused}"
                );
                if stage.same_format(&operand) {
                    assert_eq!(
                        at_refused, at_granted,
                        "{class} {schedule}: nothing is rounded"
                    );
                    kept += 1;
                } else {
                    assert_ne!(
                        at_refused, at_granted,
                        "{class} {schedule}: the stage moved"
                    );
                    moved += 1;
                }
            }
        }
        assert!(moved > 0 && kept > 0, "moved {moved} kept {kept}");
    }

    #[cfg(feature = "metal-grouped-gemm")]
    #[test]
    fn the_expert_grouped_kernel_text_is_pinned() {
        let bound = gathered_matmul_op(300, 8, 192, 512);
        // The captures use the weight tile layout for their activation tile.
        let captured_tile = GroupedGemmFormats::staged_at(default_dequant_target()).weight_tile;
        let knobs = EmitKnobs::default()
            .with_coord_index32(false)
            .with_grouped_gemm_activation_tile(Some(captured_tile));
        let policy = NumericPolicy::bit_exact().with_input_rounding(true);
        let mut pinned = 0;
        for (class, codec) in decode_classes() {
            let bound = reading_packed(bound.clone(), bound.operands()[0].0, codec);
            let source = emit_with_knobs(&bound, policy, &knobs)
                .expect("grouped kernel emits")
                .source;
            assert!(
                source.contains("weight_tile"),
                "{class} did not take the grouped path:\n{source}"
            );
            assert_pinned(&format!("grouped_{class}"), &source);
            pinned += 1;
        }
        assert!(pinned > 0, "no decode class was pinned");
    }
}

fn packed_row_block_lowered(bound: &BoundOp, knobs: &EmitKnobs) -> Option<PackedRowBlock> {
    lowered(bound, NumericPolicy::default(), knobs).packed_row_block
}

#[cfg(feature = "metal")]
#[test]
fn lower_decides_packed_row_admission_as_the_knob_reading_classifier_did_over_every_packed_format()
{
    let fixtures: [(&str, BoundOp); 6] = [
        ("one token", packed_row_multi_token_op(1, 256, 64)),
        ("one token long k", packed_row_multi_token_op(1, 2048, 64)),
        ("eight tokens", packed_row_multi_token_op(8, 2048, 64)),
        ("ragged k", packed_row_multi_token_op(1, 288, 64)),
        ("gathered", gathered_matmul_op(2, 3, 4, 256)),
        ("tiled prefill", tiled_gemm_op(16, 512, 4)),
    ];
    let (mut compared, mut admitted, mut declined) = (0, 0, 0);
    for format in Codec::every() {
        let variants: [(&str, EmitKnobs); 3] = [
            ("default", EmitKnobs::default()),
            (
                "disabled",
                EmitKnobs::default().with_packed_row_disable(vec![codec_cache_key(format)]),
            ),
            (
                "unsafe sources",
                EmitKnobs::default().with_enable_unsafe_metal_expert_sources(true),
            ),
        ];
        for (fixture_name, fixture) in &fixtures {
            let weight_node = fixture.operands()[0].0;
            let bound = reading_packed(fixture.clone(), weight_node, format);
            let quantized = bound.operand_formats().collect::<Vec<_>>();
            for (variant, knobs) in &variants {
                let lowered_op = lowered(&bound, NumericPolicy::default(), knobs);
                let oracle = classify_packed_row_block(&bound, &quantized, knobs).is_ok()
                    && !knobs.enable_unsafe_metal_expert_sources;
                assert_eq!(
                    lowered_op.packed_row_rows.is_some(),
                    oracle,
                    "{format:?} {fixture_name} {variant}"
                );
                assert_eq!(
                    lowered_op.packed_row_block,
                    classify_packed_row_block_facts(&lowered_op, &quantized, &executes_for(knobs))
                        .ok(),
                    "{format:?} {fixture_name} {variant} packed-row block"
                );
                compared += 1;
                if oracle {
                    admitted += 1;
                } else {
                    declined += 1;
                }
            }
        }
    }
    assert!(compared > 0, "no case was compared");
    assert!(
        admitted > 0,
        "no case was admitted, so the equality is vacuous for admission"
    );
    assert!(
        declined > 0,
        "no case was declined, so the equality is vacuous for decline"
    );
}

#[cfg(feature = "metal")]
#[test]
fn lower_writes_the_packed_header_hoist_as_the_classifier_decided_over_every_packed_format() {
    let metal_executes = executes_for(&EmitKnobs::default());
    let word_dtype = DType::Layout(
        metal_executes
            .word_layout
            .expect("metal states a word layout"),
    );
    let half_layout = HARDWARE[layout_render::BUFFER_SCALARS[1].index()];
    let half_dtype = DType::Layout(half_layout);
    let wide_layout = HARDWARE
        .iter()
        .copied()
        .find(|layout| {
            layout.width() == half_layout.width()
                && HardwareScalar::of(&Msl, layout)
                    .is_some_and(|row| !layout_render::BUFFER_SCALARS.contains(&row))
        })
        .expect("a hardware row at the buffered width that metal buffers as the word");
    let wide_dtype = DType::Layout(wide_layout);
    let boolean_dtype = Codec::every()
        .find(|format| format.is_bool())
        .expect("a boolean format")
        .to_dtype()
        .expect("the boolean format names its dtype");
    let mut fixtures: Vec<(String, BoundOp)> = vec![
        ("one token".into(), packed_row_multi_token_op(1, 256, 64)),
        (
            "one token long k".into(),
            packed_row_multi_token_op(1, 2048, 64),
        ),
        (
            "eight tokens".into(),
            packed_row_multi_token_op(8, 2048, 64),
        ),
        ("ragged k".into(), packed_row_multi_token_op(1, 288, 64)),
        ("gathered".into(), gathered_matmul_op(2, 3, 4, 256)),
        (
            "tiled prefill".into(),
            tiled_gemm_op(16, 512, 4),
        ),
    ];
    for tokens in [8_u32, 16] {
        for (label, dtype) in [
            ("word output", word_dtype),
            ("narrow buffered output", half_dtype),
            ("word buffered output", wide_dtype),
            ("boolean output", boolean_dtype),
        ] {
            let mut fixture = packed_row_multi_token_op(tokens, 256, 64);
            fixture.dtype = dtype;
            fixtures.push((format!("{tokens} tokens {label}"), fixture));
        }
    }
    let mut non_product = packed_row_multi_token_op(8, 256, 64);
    if let BoundOpKind::Reduce { reduce_op, .. } = &mut non_product.kind {
        *reduce_op = ScalarOp::Maximum;
    }
    fixtures.push(("non-product body".into(), non_product));
    fixtures.push(("gathered weight".into(), gathered_matmul_op(8, 3, 4, 256)));
    let (mut compared, mut admitted, mut declined) = (0, 0, 0);
    for format in Codec::every() {
        let hoist_on = EmitKnobs::default().with_q4_0_multi_row_hoist(true);
        let variants: [(&str, EmitKnobs); 4] = [
            ("default", EmitKnobs::default()),
            ("hoist on", hoist_on.clone()),
            (
                "hoist on unsafe sources",
                hoist_on
                    .clone()
                    .with_enable_unsafe_metal_expert_sources(true),
            ),
            (
                "hoist on packed-row disabled",
                hoist_on.with_packed_row_disable(vec![codec_cache_key(format)]),
            ),
        ];
        for (fixture_name, fixture) in &fixtures {
            let weight_node = fixture.operands()[0].0;
            let bound = reading_packed(fixture.clone(), weight_node, format);
            for (variant, knobs) in &variants {
                let expected_of = |op: &BoundOp| -> bool {
                    let Some(block) = &op.packed_row_block else {
                        return false;
                    };
                    let BoundOpKind::Reduce { reduce_op, .. } = &op.kind else {
                        return false;
                    };
                    let quantized = op.operand_formats().collect::<Vec<_>>();
                    fast_q4_0_admitted(op, &quantized, block, *reduce_op, false)
                        && packed_row_block_token_total(block, &op.extents) > 1
                        && executes_for(knobs).header_hoists(&block.codec)
                };
                let lowered_op = lowered(&bound, NumericPolicy::default(), knobs);
                let expected = expected_of(&lowered_op);
                assert_eq!(
                    lowered_op.packed_row_header_hoist, expected,
                    "{format:?} {fixture_name} {variant}"
                );
                compared += 1;
                if expected {
                    admitted += 1;
                } else {
                    declined += 1;
                }
                let stripped = expert_source_described(
                    &bound,
                    weight_node,
                    None,
                    NumericPolicy::default(),
                    knobs,
                );
                let stripped_expected = expected_of(&stripped);
                assert_eq!(
                    stripped.packed_row_header_hoist, stripped_expected,
                    "{format:?} {fixture_name} {variant} stripped"
                );
                compared += 1;
                if stripped_expected {
                    admitted += 1;
                } else {
                    declined += 1;
                }
            }
        }
    }
    println!("header hoist compared={compared} admitted={admitted} declined={declined}");
    assert_eq!(compared, 4864, "every format x fixture x knob cell x both ops");
    assert_eq!(admitted, 6, "only the hoist-on multi-token word cases admit");
    assert_eq!(declined, 4858, "everything else declines");
}

#[cfg(feature = "metal")]
#[test]
fn lower_declines_the_packed_row_block_for_a_narrow_routed_activation() {
    let fixture = gathered_matmul_op(1, 3, 4, 256);
    let weight_node = fixture.operands()[0].0;
    let wide_knobs = EmitKnobs::default();
    let word = executes_for(&wide_knobs)
        .word_layout
        .expect("metal states a word layout");
    let narrow_dtype = Codec::every()
        .filter_map(|format| format.to_dtype())
        .find(|dtype| {
            matches!(dtype, DType::Layout(layout) if layout.width() < word.width())
        })
        .expect("a codec decodes to a layout narrower than the word");
    let mut checked_wide = false;
    for format in Codec::every() {
        let bound = reading_packed(fixture.clone(), weight_node, format);
        let quantized = bound.operand_formats().collect::<Vec<_>>();
        let wide = lowered(&bound, NumericPolicy::default(), &wide_knobs);
        if wide.packed_row_block.is_none() {
            continue;
        }
        assert_eq!(
            wide.packed_row_block,
            classify_packed_row_block_facts(&wide, &quantized, &executes_for(&wide_knobs)).ok()
        );
        let activation_slot = crate::bind_plan::routed_product_activation(&bound)
            .expect("the gathered fixture is a routed product");
        let activation_node = bound.operands()[activation_slot].0;
        let narrow_knobs = knobs_reading(activation_node, narrow_dtype);
        let narrow = lowered(&bound, NumericPolicy::default(), &narrow_knobs);
        assert_eq!(narrow.routed_activation_dtype, Some(narrow_dtype));
        assert_eq!(narrow.packed_row_rows, None);
        assert_eq!(narrow.packed_row_block, None);
        assert_eq!(
            narrow.packed_row_block,
            classify_packed_row_block_facts(&narrow, &quantized, &executes_for(&narrow_knobs))
                .ok()
        );
        checked_wide = true;
        break;
    }
    assert!(checked_wide, "no format admits the wide routed activation");
}

#[cfg(feature = "metal")]
fn reshape_packed_row_for_body_selection(bound: &mut BoundOp, shape: usize) {
    match shape {
        1 => {
            if let BoundOpKind::Reduce { element_body, .. } = &mut bound.kind {
                element_body.steps.push(proxima_tensor::BodyStep {
                    op: ScalarOp::Negate,
                    args: vec![StepArg::Step(0)],
                });
            }
        }
        2 => {
            if let BoundOpKind::Reduce { reduce_op, .. } = &mut bound.kind {
                *reduce_op = ScalarOp::Maximum;
            }
        }
        3 => {
            if let BoundOpKind::Reduce { epilogue_body, .. } = &mut bound.kind {
                *epilogue_body = ComposedBody {
                    steps: vec![proxima_tensor::BodyStep {
                        op: ScalarOp::Add,
                        args: vec![StepArg::Operand(0), StepArg::Operand(0)],
                    }],
                };
            }
        }
        _ => {}
    }
}

#[cfg(feature = "metal")]
#[test]
fn lowered_packed_row_body_is_pinned_over_every_format() {
    let fixture = packed_row_multi_token_op(1, 256, 64);
    let weight_node = fixture.operands()[0].0;
    let metal_facts = executes();
    let word_layout = metal_facts
        .word_layout
        .expect("metal states its word layout");
    let narrow_dtype = Codec::every()
        .filter_map(|format| format.to_dtype())
        .find(|dtype| {
            matches!(dtype, DType::Layout(layout) if !layout.is_integer() && layout.width() < word_layout.width())
        })
        .expect("a codec decodes to a layout narrower than the word");
    let integer_dtype = NAMED_LAYOUTS
        .iter()
        .find(|(layout, _name)| layout.is_integer())
        .map(|(layout, _name)| DType::Layout(*layout))
        .expect("a named layout is an integer layout");
    let dtypes: [(&str, DType); 3] = [
        ("word", DType::Layout(word_layout)),
        ("narrow", narrow_dtype),
        ("integer", integer_dtype),
    ];
    let shapes: [&str; 4] = [
        "plain product",
        "negated product",
        "non-add reduce",
        "with epilogue",
    ];
    let facts_cells: [(&str, Executes); 3] = [
        ("metal default", metal_facts),
        (
            "metal without references",
            executes().with_packed_row_references(&[]),
        ),
        ("cpu", Executes::CPU),
    ];
    let (mut compared, mut admitted, mut declined) = (0, 0, 0);
    let (mut reference_count, mut levels_count, mut flat_count) = (0, 0, 0);
    let (mut planes_count, mut generic_count, mut expert_with_block) = (0, 0, 0);
    for format in Codec::every() {
        for (dtype_name, dtype) in &dtypes {
            for (shape_index, shape_name) in shapes.iter().enumerate() {
                let mut bound = reading_packed(fixture.clone(), weight_node, format);
                bound.dtype = *dtype;
                reshape_packed_row_for_body_selection(&mut bound, shape_index);
                for expert_source_mode in [false, true] {
                    for (facts_name, cell_facts) in &facts_cells {
                        let facts = cell_facts.with_unsafe_expert_sources(expert_source_mode);
                        let mut ops = [bound.clone()];
                        lower(&mut ops, NumericPolicy::default(), &facts);
                        let lowered_op = &ops[0];
                        let case = format!(
                            "{format:?} {dtype_name} {shape_name} expert {expert_source_mode} {facts_name}"
                        );
                        assert_eq!(
                            lowered_op.packed_row_body.is_some(),
                            lowered_op.packed_row_block.is_some(),
                            "{case}"
                        );
                        compared += 1;
                        if expert_source_mode && lowered_op.packed_row_block.is_some() {
                            expert_with_block += 1;
                        }
                        match lowered_op.packed_row_body {
                            Some(PackedRowBody::Reference(_)) => reference_count += 1,
                            Some(PackedRowBody::Levels) => levels_count += 1,
                            Some(PackedRowBody::FlatByteRun) => flat_count += 1,
                            Some(PackedRowBody::Planes) => planes_count += 1,
                            Some(PackedRowBody::GenericLaneSpread) => generic_count += 1,
                            None => {}
                        }
                        if lowered_op.packed_row_body.is_some() {
                            admitted += 1;
                        } else {
                            declined += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(compared > 0, "no case was compared");
    assert!(admitted > 0, "no case was admitted, so the equality is vacuous");
    assert!(declined > 0, "no case was declined, so the equality is vacuous");
    assert!(reference_count > 0, "no reference body was selected");
    assert!(levels_count > 0, "no level body was selected");
    assert!(flat_count > 0, "no flat byte-run body was selected");
    assert!(planes_count > 0, "no plane body was selected");
    assert!(generic_count > 0, "no generic body was selected");
    assert_eq!(expert_with_block, 0, "expert source mode admitted a block");
    assert_eq!(
        (
            compared,
            admitted,
            declined,
            reference_count,
            levels_count,
            flat_count,
            planes_count,
            generic_count,
            expert_with_block
        ),
        (2736, 220, 2516, 6, 8, 4, 20, 182, 0),
        "compared, admitted, declined, reference, levels, flat byte-run, planes, generic, \
         expert with a block; recorded from the oracle comparison"
    );
}

#[cfg(feature = "metal")]
#[test]
fn the_rendered_level_kernel_stages_its_table_exactly_when_lower_wrote_stage_words() {
    let fixtures: [(&str, BoundOp, bool); 3] = [
        (
            "one token short k",
            matmul_op_with_reduce(4, 2048, 1, ScalarOp::Add),
            true,
        ),
        ("one token", packed_row_multi_token_op(1, 2048, 64), true),
        (
            "eight tokens",
            packed_row_multi_token_op(8, 2048, 64),
            false,
        ),
    ];
    let variants: [(&str, EmitKnobs); 3] = [
        ("default", EmitKnobs::default()),
        ("eight rows", EmitKnobs::default().with_packed_rows(Some(8))),
        (
            "unsafe sources",
            EmitKnobs::default().with_enable_unsafe_metal_expert_sources(true),
        ),
    ];
    let (mut compared, mut staged, mut in_place, mut multi_row) = (0, 0, 0, 0);
    for format in Codec::every().filter(|format| matches!(format, Codec::Levels(_))) {
        let stage_marker = format!("{}_stage[", codec_element_fn_name(format));
        for (fixture_name, fixture, single_row) in &fixtures {
            let weight_node = fixture.operands()[0].0;
            let bound = reading_packed(fixture.clone(), weight_node, format);
            for (variant, knobs) in &variants {
                let case = format!("{format:?} {fixture_name} {variant}");
                let lowered_op = lowered(&bound, NumericPolicy::default(), knobs);
                let kernel = match emit_with_knobs(&bound, NumericPolicy::default(), knobs) {
                    Ok(kernel) => {
                        assert_eq!(
                            lowered_op.packed_row_refusal, None,
                            "{case}: emitted a refused op"
                        );
                        kernel
                    }
                    Err(error) if lowered_op.packed_row_refusal.is_some() => {
                        assert!(
                            matches!(error, EmitError::PackedRowNotServed { .. }),
                            "{case}: lower refused the op but emit failed otherwise: {error:?}"
                        );
                        assert_eq!(lowered_op.packed_row_rows, None, "{case}");
                        continue;
                    }
                    Err(_) if lowered_op.packed_row_rows.is_none() => continue,
                    Err(error) => {
                        panic!("{case}: lower admitted the op but emit failed: {error:?}")
                    }
                };
                let words = lowered_op.packed_row_level_stage_words;
                assert_eq!(
                    kernel.source.contains(&stage_marker),
                    words.is_some(),
                    "{case}"
                );
                compared += 1;
                match (words, *single_row) {
                    (Some(_), _) => staged += 1,
                    (None, true) => in_place += 1,
                    (None, false) => multi_row += 1,
                }
            }
        }
    }
    assert!(compared > 0, "no case was compared");
    assert!(
        staged > 0,
        "no level format staged, so the equality is vacuous for staging"
    );
    assert!(
        in_place > 0,
        "no single-row case stayed in place, so the equality is vacuous for decline"
    );
    assert!(multi_row > 0, "no multi-row case was compared");
}

#[cfg(feature = "metal")]
#[test]
fn lower_writes_the_packed_row_count_from_the_bound_layout_over_every_packed_format() {
    let fixture = packed_row_multi_token_op(1, 256, 64);
    let weight_node = fixture.operands()[0].0;
    let narrow = u32::try_from(crate::sized::PACKED_ROWS_PER_GROUP_Q6K).expect("fits u32");
    let base = u32::try_from(PACKED_ROWS_PER_GROUP).expect("fits u32");
    let (mut checked_default, mut checked_override) = (0, 0);
    for format in Codec::every() {
        let bound = reading_packed(fixture.clone(), weight_node, format);
        let layout_rows = format
            .block_layout()
            .filter(|layout| *layout == BlockLayout::Q6_K)
            .map_or(base, |_| narrow);
        for (knobs, expected_rows, checked) in [
            (EmitKnobs::default(), layout_rows, &mut checked_default),
            (
                EmitKnobs::default().with_packed_rows(Some(8)),
                if layout_rows == narrow { narrow } else { 8 },
                &mut checked_override,
            ),
        ] {
            let lowered_op = lowered(&bound, NumericPolicy::default(), &knobs);
            if lowered_op.packed_row_rows.is_some() {
                assert_eq!(
                    lowered_op.packed_row_rows,
                    Some(expected_rows),
                    "{format:?}"
                );
                *checked += 1;
            }
        }
    }
    assert!(
        checked_default > 0,
        "no admitted format was checked under the default"
    );
    assert!(
        checked_override > 0,
        "no admitted format was checked under the override"
    );
}

#[cfg(feature = "metal")]
#[test]
fn emitted_packed_row_split_and_lane_run_agree_with_their_keys_over_every_packed_format() {
    let policies = [NumericPolicy::default(), NumericPolicy::llama_relaxed()];
    let (mut compared, mut split_cases, mut lane_run_cases, mut neither_cases) = (0, 0, 0, 0);
    for format in Codec::every() {
        for (tokens, reduction) in [(1, 256), (1, 2048), (8, 2048)] {
            for (policy, k_split, lane_run) in policies.iter().flat_map(|&policy| {
                [1u64, 2, 4]
                    .into_iter()
                    .flat_map(move |split| [0usize, 8].map(move |run| (policy, split, run)))
            }) {
                let knobs = EmitKnobs::default()
                    .with_packed_k_split(k_split)
                    .with_packed_rows_ksplit(2)
                    .with_packed_lane_run_bytes(lane_run);
                let fixture = packed_row_multi_token_op(tokens, reduction, 64);
                let weight_node = fixture.operands()[0].0;
                let bound = reading_packed(fixture, weight_node, format);
                if packed_row_block_lowered(&bound, &knobs).is_none() {
                    continue;
                }
                let key = kernel_cache_key_with_knobs(&bound, policy, &knobs).expect("key builds");
                let source = emit_with_knobs(&bound, policy, &knobs)
                    .expect("kernel emits")
                    .source;
                let case = format!(
                    "{format:?} tokens {tokens} k {reduction} split {k_split} run {lane_run} {policy:?}"
                );
                assert_eq!(
                    key.contains("_ks"),
                    source.contains("partial_sums"),
                    "the key's split token and the text's split partials agree: {case}"
                );
                assert_eq!(
                    key.contains("_lr"),
                    source.contains("sumq * d"),
                    "the key's lane-run token and the text's run body agree: {case}"
                );
                compared += 1;
                match (key.contains("_ks"), key.contains("_lr")) {
                    (true, _) => {
                        assert!(
                            scalar_run_read(format, &executes()).is_some(),
                            "only a scalar-run lane splits K: {case}"
                        );
                        split_cases += 1;
                    }
                    (false, true) => lane_run_cases += 1,
                    (false, false) => neither_cases += 1,
                }
            }
        }
    }
    assert_eq!(
        (compared, split_cases, lane_run_cases, neither_cases),
        (456, 16, 6, 434),
        "the case counts recorded from the pre-slice differential test"
    );
}

fn super_block_formats() -> Vec<Codec> {
    Codec::ALL
        .into_iter()
        .filter(|format| !format.is_quantized_activation())
        .filter(|format| {
            format
                .block_layout()
                .is_some_and(|layout| layout.elements == 256)
        })
        .filter(|format| run_admits(format, 8))
        .collect()
}

fn super_block_tiled_knobs(format: Codec) -> EmitKnobs {
    EmitKnobs::default().with_packed_row_disable(vec![codec_cache_key(format)])
}

#[test]
fn super_block_tiled_fixtures_emit_the_lane_owned_block_walk_for_every_run_admitted_format() {
    let formats = super_block_formats();
    assert!(formats.len() >= 3, "{} super-block formats", formats.len());
    for format in formats {
        let knobs = super_block_tiled_knobs(format);
        let wave = executes_for(&knobs)
            .wave_width
            .expect("metal states a wave width");
        let below_tiled_minimum = executes_for(&knobs)
            .contraction
            .map_or(16, |limits| limits.tiled_min_tokens_for(Some(&format)) - 1)
            .clamp(1, 16);
        let fixtures: [(&str, BoundOp); 3] = [
            ("one super-block", tiled_gemm_op(1, 256, 4)),
            ("four super-blocks", tiled_gemm_op(1, 1024, 4)),
            (
                "prefill tokens",
                tiled_gemm_op(
                    u32::try_from(below_tiled_minimum).expect("at most 16"),
                    512,
                    4,
                ),
            ),
        ];
        for (name, dense) in fixtures {
            let weight_node = dense.operands()[0].0;
            let op = reading_packed(dense, weight_node, format);
            let bound = lowered(&op, NumericPolicy::llama_relaxed(), &knobs);
            let name = format!("{format:?} {name}");
            assert_eq!(bound.reduce_lane_run, Some(8), "{name}");
            assert_eq!(bound.reduce_width, Some(wave), "{name}");
            assert!(
                packed_row_block_lowered(&bound, &knobs).is_none(),
                "{name}: the row-blocked body must be switched off so the cooperative arm renders"
            );
            let source = emit_with_knobs(&op, NumericPolicy::llama_relaxed(), &knobs)
                .expect("emits")
                .source;
            assert!(
                source.contains("block_start"),
                "{name}: the super-block tiled arm's block walk is missing:\n{source}"
            );
            assert!(
                source.contains("tiled_run_lane("),
                "{name}: the arm must decode through the shared run:\n{source}"
            );
        }
    }
}

#[test]
fn packed_row_identity_facts_match_the_relowered_executes_for_values() {
    let relowered = executes_for(&EmitKnobs::default().with_packed_rows(None));

    assert_eq!(
        stated_activation_rows_per_fold(),
        relowered.activation_rows_per_fold
    );
    for codec in Codec::every() {
        let expected = crate::lowering::packed_rows_for(&codec, &relowered)
            .and_then(|rows| usize::try_from(rows).ok());
        assert_eq!(default_packed_rows(&codec), expected, "{codec:?}");
    }
    for token_total in 1u64..=16 {
        let rows = stated_activation_rows_per_fold().expect("metal states an activation group");
        let new_way = (token_total > 1 && Some(rows) != stated_activation_rows_per_fold())
            .then_some(u64::from(rows));
        let old_way = (token_total > 1 && Some(rows) != relowered.activation_rows_per_fold)
            .then_some(u64::from(rows));
        assert_eq!(new_way, old_way, "token_total {token_total}");
    }
}

fn lone_packed_lowered_op() -> BoundOp {
    let bound = q4k_row(matmul_op(4, 256, 5));
    lowered(&bound, NumericPolicy::default(), &EmitKnobs::default())
}

#[test]
fn packed_row_check_accepts_an_ordinary_lowered_packed_op() {
    let op = lone_packed_lowered_op();

    assert!(
        op.activation_rows_per_fold.is_some(),
        "lower stated the rows"
    );
    assert_eq!(require_packed_row_lowered(&op), Ok(()));
    emit(&op, NumericPolicy::default()).expect("a lowered packed op still emits");
}

#[test]
fn packed_row_check_refuses_a_lone_packed_reduce_with_no_activation_rows() {
    let mut op = lone_packed_lowered_op();
    let grid = grid_spec(
        &op,
        &op.operand_formats().collect::<Vec<_>>(),
        NumericPolicy::default(),
        false,
        &EmitKnobs::default(),
    )
    .expect("grid resolves");
    op.activation_rows_per_fold = None;

    assert_eq!(
        require_packed_row_lowered(&op),
        Err(EmitError::PackedRowNotLowered { node: op.node })
    );
    assert_eq!(
        kernel_cache_key_for_grid_with_layout(
            &op,
            NumericPolicy::default(),
            &EmitKnobs::default(),
            &grid,
            default_dense_mma_input_layout(&op, NumericPolicy::default()),
            AttentionRowSchedule::legacy(),
        ),
        Err(EmitError::PackedRowNotLowered { node: op.node })
    );
}

#[test]
fn packed_row_check_refuses_admitted_rows_with_no_activation_rows() {
    let mut op = lone_packed_lowered_op();
    op.packed_row_rows = Some(4);
    op.activation_rows_per_fold = None;

    assert_eq!(
        require_packed_row_lowered(&op),
        Err(EmitError::PackedRowNotLowered { node: op.node })
    );
}

#[test]
fn packed_row_check_refuses_a_k_split_with_no_k_split_rows() {
    let mut op = lone_packed_lowered_op();
    op.packed_row_k_split = Some(2);
    op.packed_row_simdgroup_rows = None;

    assert_eq!(
        require_packed_row_lowered(&op),
        Err(EmitError::PackedRowNotLowered { node: op.node })
    );
}

#[test]
fn packed_row_check_treats_a_declined_admission_as_legal() {
    let mut op = lone_packed_lowered_op();
    op.packed_row_rows = None;

    assert_eq!(require_packed_row_lowered(&op), Ok(()));
}

#[test]
fn shared_level_reads_per_lane_equals_the_metal_level_body_for_every_level_format() {
    let wave = executes_for(&EmitKnobs::default())
        .wave_width
        .expect("metal states a wave width") as usize;
    let mut compared = 0;
    for codec in Codec::ALL {
        let Codec::Levels(format) = codec else {
            continue;
        };
        let layout = format.packing();
        let codes = LevelCodes {
            table: &format.levels,
            element_fn: codec_element_fn_name(codec),
            staged: false,
        };
        for rows in 1..=8 {
            for simdgroups in [1, 2] {
                let launch =
                    SubBlockMatvecGeometry::for_levels(&format.levels, rows, simdgroups, wave);
                let metal = level_reads_per_lane(&layout, &codes, &launch).ok();
                let shared = crate::lowering::packed_row::level_reads_per_lane(&format, rows, wave);
                assert_eq!(
                    shared, metal,
                    "{codec:?} rows {rows} simdgroups {simdgroups}"
                );
            }
        }
        compared += 1;
    }
    assert!(compared > 0, "no level format was compared");
}

#[cfg(feature = "metal")]
pub(super) fn two_reduce_dim_permuted_weight_op(rows: u32, left: u32, right: u32) -> BoundOp {
    let dtype = matmul_op(rows, left, right).dtype;
    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype,
            shape: vec![
                Extent::Static(rows),
                Extent::Static(right),
                Extent::Static(left),
            ],
            name: None,
        },
    );
    let activation = append(
        &mut program,
        Op::Input {
            dtype,
            shape: vec![Extent::Static(left), Extent::Static(right)],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype,
            body: ScalarOp::Multiply,
            operands: vec![
                (weight, IndexMap::Affine(map::projection(3, &[0, 2, 1]))),
                (activation, IndexMap::Affine(map::projection(3, &[1, 2]))),
            ],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0])),
            keep: Keep::Reduce,
            name: Some("two_reduce_dim_permuted_weight_matvec".into()),
        }),
    );
    let shapes = infer(&program, &[]).expect("permuted two-reduce-dim matvec infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("permuted two-reduce-dim matvec binds")
    .into_iter()
    .next()
    .expect("one fused bound emitted")
}

#[cfg(feature = "metal")]
fn served_by_another_form(op: &BoundOp) -> bool {
    matches!(
        op.contraction_form,
        Some(ContractionForm::Tiled | ContractionForm::Grouped)
    ) || op.reduce_lane_run.is_some()
        || op.staged_matvec_rows.is_some()
        || op.packed_row_k_split.is_some()
        || op.packed_row_lane_run_bytes.is_some()
}

/// Reads `fixture`'s `weight_slot` as every packed codec in turn and, for each one the row-blocked
/// classifier rejects with `expected`'s reason, asserts `lower` and Metal emit agree: a refused
/// op has no packed rows and its emit is `PackedRowNotServed` naming the same text, and an op
/// another lowered form serves carries no refusal. Returns how many codecs were refused.
#[cfg(feature = "metal")]
fn refused_packed_rows(
    fixture: &BoundOp,
    weight_slot: usize,
    knobs: &EmitKnobs,
    expected: &PackedRowBlockRejection,
) -> usize {
    let facts = executes_for(knobs);
    let weight_node = fixture.operands()[weight_slot].0;
    let mut refused = 0;
    for codec in Codec::every() {
        let bound = reading_packed(fixture.clone(), weight_node, codec);
        let lowered_op = lowered(&bound, NumericPolicy::default(), knobs);
        let quantized = lowered_op.operand_formats().collect::<Vec<_>>();
        let Err(reason) = classify_packed_row_block_facts(&lowered_op, &quantized, &facts) else {
            continue;
        };
        if core::mem::discriminant(&reason) != core::mem::discriminant(expected) {
            continue;
        }
        assert_eq!(lowered_op.packed_row_rows, None, "{codec:?}");
        if served_by_another_form(&lowered_op) {
            assert_eq!(
                lowered_op.packed_row_refusal, None,
                "{codec:?} is served by another form"
            );
            continue;
        }
        let text = lowered_op
            .packed_row_refusal
            .unwrap_or_else(|| panic!("{codec:?}: lower wrote no refusal for {reason:?}"));
        assert_eq!(Some(text), reason.refusal(), "{codec:?}");
        match emit_with_knobs(&bound, NumericPolicy::default(), knobs) {
            Err(EmitError::PackedRowNotServed {
                node,
                reason: stated,
                ..
            }) => {
                assert_eq!(node, lowered_op.node, "{codec:?}");
                assert_eq!(stated, text, "{codec:?}");
            }
            Err(error) => panic!("{codec:?}: expected PackedRowNotServed, got {error:?}"),
            Ok(_) => panic!("{codec:?}: a refused packed matvec fell back to a kernel"),
        }
        refused += 1;
    }
    refused
}

#[cfg(feature = "metal")]
#[test]
fn a_packed_reduce_whose_reduce_dims_do_not_fold_contiguously_declines_to_the_cooperative_kernel() {
    // PROXNUM-775 FIX-36: the cooperative kernel serves these ops with CPU parity, so the
    // decline writes no packed_row_refusal (qwen35 sequence tail projection, node 21).
    let fixture = two_reduce_dim_permuted_weight_op(8, 64, 4);
    let declined = declines_without_a_refusal(
        &fixture,
        |_| EmitKnobs::default(),
        &PackedRowBlockRejection::ReduceDimsNotContiguous {
            reduce_dims: Vec::new(),
        },
    );
    assert!(
        declined > 0,
        "no codec declined for non-contiguous reduce dims"
    );
}

#[cfg(feature = "metal")]
#[test]
fn lower_refuses_a_packed_reduce_whose_weight_has_a_non_unit_reduce_stride() {
    let fixture = matmul_op(4, 256, 3);
    let expected = PackedRowBlockRejection::NonUnitWeightStride { stride: 3 };
    let refused = refused_packed_rows(&fixture, 1, &EmitKnobs::default(), &expected);
    assert!(
        refused > 0,
        "no codec was refused for a non-unit weight stride"
    );
}

#[cfg(feature = "metal")]
#[test]
fn a_ragged_reduce_extent_stays_a_decline() {
    let fixture = packed_row_multi_token_op(1, 288, 64);
    let declined = declines_without_a_refusal(
        &fixture,
        |_| EmitKnobs::default(),
        &PackedRowBlockRejection::ExtentNotBlockMultiple { extent: 288 },
    );
    assert!(declined > 0, "no codec declined for a ragged reduce extent");
}

#[cfg(feature = "metal")]
#[test]
fn a_codec_the_row_blocked_body_does_not_serve_stays_a_decline() {
    let fixture = packed_row_multi_token_op(1, 256, 64);
    let declined = declines_without_a_refusal(
        &fixture,
        |_| EmitKnobs::default(),
        &PackedRowBlockRejection::NotKQuantCodec,
    );
    assert!(
        declined > 0,
        "no codec declined as outside the row-blocked codec table"
    );
}

#[cfg(feature = "metal")]
#[test]
fn a_block_codec_body_not_rendered_for_the_reduce_stays_a_decline() {
    let fixture = matmul_op_with_reduce(4, 256, 5, ScalarOp::Maximum);
    let declined = declines_without_a_refusal(
        &fixture,
        |_| EmitKnobs::default(),
        &PackedRowBlockRejection::BlockBodyNotRendered,
    );
    assert!(
        declined > 0,
        "no block codec declined for a non-plain-product reduce"
    );
}

#[cfg(feature = "metal")]
#[test]
fn a_level_codec_body_not_rendered_for_the_reduce_stays_a_decline() {
    let fixture = matmul_op_with_reduce(4, 2048, 1, ScalarOp::Maximum);
    let declined = declines_without_a_refusal(
        &fixture,
        |_| EmitKnobs::default(),
        &PackedRowBlockRejection::LevelBodyNotRendered,
    );
    assert!(
        declined > 0,
        "no level codec declined for a non-plain-product reduce"
    );
}

#[cfg(feature = "metal")]
#[test]
fn a_multi_row_packed_reduce_the_row_body_cannot_fold_stays_a_decline() {
    let fixture = packed_row_multi_token_op(8, 2048, 64);
    let declined = declines_without_a_refusal(
        &fixture,
        |_| EmitKnobs::default(),
        &PackedRowBlockRejection::MultiRowBodyMissing,
    );
    assert!(
        declined > 0,
        "no codec declined for a missing multi-row body"
    );
}

#[cfg(feature = "metal")]
#[test]
fn lower_writes_no_refusal_when_a_tiled_lane_run_or_staged_form_serves_the_op() {
    let fixtures: [(&str, BoundOp, NumericPolicy, EmitKnobs); 4] = [
        (
            "tiled prefill",
            tiled_gemm_op(16, 512, 4),
            NumericPolicy::default(),
            EmitKnobs::default(),
        ),
        (
            "eight tokens",
            packed_row_multi_token_op(8, 2048, 64),
            NumericPolicy::default(),
            EmitKnobs::default(),
        ),
        (
            "gathered prefill",
            gathered_matmul_op(2, 3, 4, 256),
            NumericPolicy::default(),
            EmitKnobs::default(),
        ),
        (
            "permuted reduce dims",
            two_reduce_dim_permuted_weight_op(8, 64, 4),
            NumericPolicy::default(),
            EmitKnobs::default(),
        ),
    ];
    let mut checked = 0;
    for (name, fixture, policy, knobs) in &fixtures {
        let weight_node = fixture.operands()[0].0;
        for codec in Codec::every() {
            let bound = reading_packed(fixture.clone(), weight_node, codec);
            let lowered_op = lowered(&bound, *policy, knobs);
            assert_eq!(
                lowered_op.packed_row_refusal, None,
                "{name} {codec:?}: refused an op the cooperative kernel or another form serves"
            );
            checked += 1;
        }
    }
    assert!(checked > 0, "no fixture was lowered");
}

#[cfg(feature = "metal")]
#[test]
fn a_lone_packed_reduce_any_lowered_serving_form_takes_is_not_unserved() {
    let fixture = packed_row_multi_token_op(1, 2048, 64);
    let weight_node = fixture.operands()[0].0;
    let mut checked = 0;
    for codec in Codec::every() {
        let mut bare = lowered(
            &reading_packed(fixture.clone(), weight_node, codec),
            NumericPolicy::default(),
            &EmitKnobs::default(),
        );
        bare.contraction_form = None;
        bare.reduce_lane_run = None;
        bare.staged_matvec_rows = None;
        bare.packed_row_k_split = None;
        bare.packed_row_lane_run_bytes = None;
        if lone_packed_weight(&bare).is_none() {
            continue;
        }
        assert!(
            packed_row_unserved(&bare),
            "{codec:?}: nothing serves the bare op"
        );
        let mut split = bare.clone();
        split.packed_row_k_split = Some(4);
        assert!(
            !packed_row_unserved(&split),
            "{codec:?}: a K split serves the op"
        );
        let mut run = bare.clone();
        run.packed_row_lane_run_bytes = Some(8);
        assert!(
            !packed_row_unserved(&run),
            "{codec:?}: a lane run serves the op"
        );
        let mut tiled = bare.clone();
        tiled.contraction_form = Some(ContractionForm::Tiled);
        assert!(
            !packed_row_unserved(&tiled),
            "{codec:?}: a tiled form serves the op"
        );
        let mut grouped = bare.clone();
        grouped.contraction_form = Some(ContractionForm::Grouped);
        assert!(
            !packed_row_unserved(&grouped),
            "{codec:?}: a grouped form serves the op"
        );
        let mut lanes = bare.clone();
        lanes.reduce_lane_run = Some(4);
        assert!(
            !packed_row_unserved(&lanes),
            "{codec:?}: a reduce lane run serves the op"
        );
        let mut staged = bare.clone();
        staged.staged_matvec_rows = Some(4);
        assert!(
            !packed_row_unserved(&staged),
            "{codec:?}: a staged matvec serves the op"
        );
        checked += 1;
    }
    assert!(checked > 0, "no codec produced a lone-packed reduce");
}

#[cfg(feature = "metal")]
fn declines_without_a_refusal(
    fixture: &BoundOp,
    knobs_for: impl Fn(Codec) -> EmitKnobs,
    expected: &PackedRowBlockRejection,
) -> usize {
    let weight_node = fixture.operands()[0].0;
    let mut declined = 0;
    for codec in Codec::every() {
        let knobs = knobs_for(codec);
        let bound = reading_packed(fixture.clone(), weight_node, codec);
        let lowered_op = lowered(&bound, NumericPolicy::default(), &knobs);
        let quantized = lowered_op.operand_formats().collect::<Vec<_>>();
        let Err(reason) =
            classify_packed_row_block_facts(&lowered_op, &quantized, &executes_for(&knobs))
        else {
            continue;
        };
        if core::mem::discriminant(&reason) != core::mem::discriminant(expected) {
            continue;
        }
        assert_eq!(lowered_op.packed_row_rows, None, "{codec:?}");
        assert_eq!(
            lowered_op.packed_row_refusal, None,
            "{codec:?} stays a decline"
        );
        assert!(
            emit_with_knobs(&bound, NumericPolicy::default(), &knobs).is_ok(),
            "{codec:?}: a declined packed matvec still emits on the cooperative kernel"
        );
        declined += 1;
    }
    declined
}

#[cfg(feature = "metal")]
#[test]
fn a_gathered_embedding_read_of_a_packed_table_stays_a_decline() {
    let fixture = embedding_lookup_op(64, 256, 8);
    let declined = declines_without_a_refusal(
        &fixture,
        |_| EmitKnobs::default(),
        &PackedRowBlockRejection::NotCooperativeReduce,
    );
    assert!(
        declined > 0,
        "no codec declined the gather as a non-cooperative reduce"
    );
}

#[cfg(feature = "metal")]
#[test]
fn a_format_switched_off_for_the_row_blocked_body_stays_a_decline() {
    let fixture = packed_row_multi_token_op(1, 256, 64);
    let declined = declines_without_a_refusal(
        &fixture,
        |codec| EmitKnobs::default().with_packed_row_disable(vec![codec_cache_key(codec)]),
        &PackedRowBlockRejection::RowBlockSwitchedOff,
    );
    assert!(declined > 0, "no codec declined as switched off");
}

#[cfg(feature = "metal")]
#[test]
fn unsafe_expert_sources_stay_a_decline() {
    let fixture = packed_row_multi_token_op(1, 256, 64);
    let declined = declines_without_a_refusal(
        &fixture,
        |_| EmitKnobs::default().with_enable_unsafe_metal_expert_sources(true),
        &PackedRowBlockRejection::UnsafeExpertSources,
    );
    assert!(declined > 0, "no codec declined for unsafe expert sources");
}

#[cfg(feature = "metal")]
#[test]
fn a_device_that_states_no_packed_row_facts_writes_no_refusal_for_any_fixture() {
    let fixtures: [BoundOp; 5] = [
        packed_row_multi_token_op(1, 288, 64),
        packed_row_multi_token_op(8, 2048, 64),
        matmul_op(4, 256, 3),
        matmul_op_with_reduce(4, 256, 5, ScalarOp::Maximum),
        two_reduce_dim_permuted_weight_op(8, 64, 4),
    ];
    let mut compared = 0;
    for fixture in &fixtures {
        let weight_node = fixture.operands()[0].0;
        for codec in Codec::every() {
            let mut ops = [reading_packed(fixture.clone(), weight_node, codec)];
            lower(&mut ops, NumericPolicy::default(), &Executes::CPU);
            assert_eq!(ops[0].packed_row_refusal, None, "{codec:?}");
            assert_eq!(ops[0].packed_row_rows, None, "{codec:?}");
            compared += 1;
        }
    }
    assert!(compared > 0, "no fixture was lowered");
}
