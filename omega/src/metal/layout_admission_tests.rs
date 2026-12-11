use std::collections::BTreeSet;

use proxima_numeric::float_layout::{FloatLayout, NanPolicy, SignEncoding, Specials};
use proxima_numeric::{DType, NumericFormat, NumericPolicy};
use proxima_tensor::{
    AxisTerm, Extent, IndexMap, NodeId, Op, ScalarOp, TensorError, append, bind, infer, map,
};

use super::configured::prospective_input_capacity;
use super::pipeline_buffers_upload::allocation_capacity;
use super::prepare_uniforms_pack::device_element_bytes;
use super::{MetalError, bind_refusal};
use crate::block_contract::reject_unsupported_gpu_dtype;
use crate::msl::{emit, executes};
use proxima_tensor::bind::LeafFormats;
use proxima_tensor::cpu::QuantizedBlock;

const E4M3_FROM_FIELDS: FloatLayout = FloatLayout {
    exponent_bits: 4,
    mantissa_bits: 3,
    specials: Specials::NanOnly,
    bias_override: None,
    sign: SignEncoding::Magnitude,
    nan: NanPolicy::IEEE,
};

fn negate_program(dtype: DType) -> Vec<Op> {
    let mut program = Vec::new();
    let source = append(
        &mut program,
        Op::Input {
            dtype,
            shape: vec![Extent::Static(4), Extent::Static(8)],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Elementwise {
            dtype,
            body: ScalarOp::Negate,
            operands: vec![(source, IndexMap::Affine(map::projection(2, &[0, 1])))],
            name: None,
        },
    );
    program
}

fn gathered_program(table_dtype: DType, indices_dtype: DType) -> Vec<Op> {
    let mut program = Vec::new();
    let table = append(
        &mut program,
        Op::Input {
            dtype: table_dtype,
            shape: vec![Extent::Static(8)],
            name: None,
        },
    );
    let indices = append(
        &mut program,
        Op::Input {
            dtype: indices_dtype,
            shape: vec![Extent::Static(4)],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Elementwise {
            dtype: table_dtype,
            body: ScalarOp::Negate,
            operands: vec![(
                table,
                IndexMap::Computed {
                    indices,
                    index_map: map::projection(1, &[0]),
                    base: map::IndexPattern {
                        iter_rank: 1,
                        axes: vec![map::AxisIndex {
                            terms: core::iter::once(AxisTerm::projection(0)).collect(),
                            offset: 0,
                            len: None,
                        }],
                    },
                    gathered_dim: 0,
                },
            )],
            name: None,
        },
    );
    program
}

fn emitted_source(program: &[Op]) -> String {
    let shapes = infer(program, &[]).expect("the negate program infers");
    let terminal = NodeId((program.len() - 1) as u32);
    let bound = bind(program, &shapes, &[terminal], NumericPolicy::default())
        .expect("the negate program lowers")
        .into_iter()
        .next()
        .expect("one bound op");
    emit(&bound, NumericPolicy::default())
        .expect("the layout operand emits")
        .source
}

fn expected_token(layout: &FloatLayout) -> &'static str {
    if *layout == FloatLayout::F16 {
        "half"
    } else {
        "float"
    }
}

#[proxima::test]
#[case::binary32(FloatLayout::BF32)]
#[case::binary16(FloatLayout::F16)]
#[case::brain16(FloatLayout::BF16)]
#[case::e5m2_saturating(FloatLayout::E5M2_SATURATING)]
#[case::e2m1(FloatLayout::E2M1)]
#[case::e3m2(FloatLayout::E3M2)]
#[case::e2m3(FloatLayout::E2M3)]
#[case::e4m3_from_fields(E4M3_FROM_FIELDS)]
async fn float_layout_admit_planner_accepts_layout_operand_and_output(#[case] layout: FloatLayout) {
    let program = negate_program(DType::Layout(layout));

    reject_unsupported_gpu_dtype(&program, &BTreeSet::new(), &executes())
        .expect("a float layout is admitted as operand and output");

    let source = emitted_source(&program);
    let token = expected_token(&layout);
    assert!(
        source.contains(&format!("device const {token}")),
        "the operand buffer is declared {token}:\n{source}"
    );
    assert!(
        source.contains(&format!("device {token}")),
        "the output buffer is declared {token}:\n{source}"
    );
}

#[test]
fn float_layout_admit_rejects_float64() {
    let program = negate_program(DType::FLOAT64);

    let rejection = reject_unsupported_gpu_dtype(&program, &BTreeSet::new(), &executes());

    assert!(
        matches!(rejection, Err(TensorError::NotLowerable { .. })),
        "{rejection:?}"
    );
}

#[test]
fn float_layout_admit_rejects_int128_operand() {
    let program = negate_program(DType::INT128);

    let rejection = reject_unsupported_gpu_dtype(&program, &BTreeSet::new(), &executes());

    assert!(
        matches!(rejection, Err(TensorError::NotLowerable { .. })),
        "{rejection:?}"
    );
}

#[test]
fn float_layout_admit_keeps_gather_index_exemption() {
    let program = gathered_program(DType::Layout(E4M3_FROM_FIELDS), DType::INT32);

    reject_unsupported_gpu_dtype(&program, &BTreeSet::new(), &executes())
        .expect("a gather's Int32 indices stay exempt");

    let not_an_index = negate_program(DType::INT32);
    assert!(
        reject_unsupported_gpu_dtype(&not_an_index, &BTreeSet::new(), &executes()).is_err(),
        "Int32 as a non-index operand stays rejected"
    );

    let wrapped = wrap_index_reads(program.clone(), false);
    reject_unsupported_gpu_dtype(&wrapped, &BTreeSet::new(), &executes())
        .expect("the Int32 input read only by the index wrap stays exempt");

    let escaping = wrap_index_reads(program, true);
    let rejection = reject_unsupported_gpu_dtype(&escaping, &BTreeSet::new(), &executes());
    assert!(
        matches!(rejection, Err(TensorError::NotLowerable { node, .. }) if node == NodeId(1)),
        "an index input also read as data stays rejected: {rejection:?}"
    );
}

#[test]
fn float_layout_admit_buffer_bytes_derive_from_layout_fields() {
    let binary16_by_fields = FloatLayout {
        exponent_bits: 5,
        mantissa_bits: 10,
        specials: Specials::InfinityOnOverflow,
        bias_override: Some(15),
        sign: SignEncoding::Magnitude,
        nan: NanPolicy::IEEE,
    };
    let cases = [
        (DType::Layout(FloatLayout::BF32), 4),
        (DType::Layout(FloatLayout::F16), 2),
        (DType::Layout(binary16_by_fields), 2),
        (DType::Layout(FloatLayout::BF16), 4),
        (DType::Layout(FloatLayout::E5M2_SATURATING), 4),
        (DType::Layout(FloatLayout::E2M1), 4),
        (DType::Layout(E4M3_FROM_FIELDS), 4),
    ];

    let observed = cases.map(|(dtype, _)| device_element_bytes(dtype));

    assert_eq!(observed, cases.map(|(_, bytes)| bytes));
}

/// A `QuantizedBlock::Packed` whose codec has no Metal unpack kernel must be a
/// typed refusal, never a silent read of packed bytes as `f32` elements.
///
/// The bind stamps the format each block declares on its operand and admits it when a renderer
/// spells it (`bind_plan::admit_formats`); a refusal reaches the caller as this typed
/// `UnsupportedPackedCodec` (`bind_refusal`), never as packed bytes read as `f32` elements.
/// Asserted for every format a renderer spells (`render::lowers`), none picked by name.
#[test]
fn every_lowerable_packed_codec_stays_packed_on_device() {
    let program = negate_program(DType::Layout(E4M3_FROM_FIELDS));
    let leaf = NodeId(0);
    assert_eq!(
        LeafFormats::from_blocks(&program, &[QuantizedBlock::Float32(&[])]).get(leaf),
        None,
        "a Float32 carrier legitimately has no format"
    );

    let mut exercised = 0;
    for format in NumericFormat::ALL.into_iter().filter(crate::render::lowers) {
        let bytes = vec![0u8; usize::from(format.packed_bytes())];
        let formats = LeafFormats::from_blocks(
            &program,
            &[QuantizedBlock::Packed {
                codec: format,
                bytes: &bytes,
            }],
        );
        assert_eq!(
            formats.get(leaf),
            Some(format),
            "{format:?}: the operand stays packed on device"
        );

        let refusal = bind_refusal(
            TensorError::NotLowerable {
                node: leaf,
                reason: crate::bind_plan::UNRENDERABLE_FORMAT,
            },
            &formats,
        );
        assert!(
            matches!(refusal, MetalError::UnsupportedPackedCodec { node, .. } if node == leaf),
            "{format:?}: {refusal:?}"
        );
        exercised += 1;
    }
    assert!(exercised > 0, "no lowerable format exercised the admission");
}

#[test]
fn zero_length_input_reserves_the_capacity_of_its_own_dtype() {
    let narrow_by_fields = FloatLayout {
        exponent_bits: 5,
        mantissa_bits: 10,
        specials: Specials::InfinityOnOverflow,
        bias_override: Some(15),
        sign: SignEncoding::Magnitude,
        nan: NanPolicy::IEEE,
    };
    let dtype = DType::Layout(narrow_by_fields);

    let (mapping, physical) =
        prospective_input_capacity(0, 0, dtype).expect("a zero-length input has a capacity");

    assert_eq!(mapping, None);
    assert_eq!(
        physical,
        allocation_capacity(0, dtype).expect("capacity of one element") as u64
    );
}

// the negative-index wrap `Select(0 > idx, idx + extent, idx)` reads a gathered program's index
// input through ordinary elementwise nodes before the gather's `indices` node; `escapes` adds one
// more reader of that input outside the wrap. every dtype comes from the program it wraps.
fn wrap_index_reads(mut program: Vec<Op>, escapes: bool) -> Vec<Op> {
    let (table_dtype, indices_dtype) = (program[0].dtype(), program[1].dtype());
    let ids = NodeId(1);
    let read = || IndexMap::Affine(map::projection(1, &[0]));
    let mut elementwise = |dtype, body, operands: Vec<NodeId>| {
        let operands = operands.into_iter().map(|node| (node, read())).collect();
        append(
            &mut program,
            Op::Elementwise {
                dtype,
                body,
                operands,
                name: None,
            },
        )
    };
    let negative = elementwise(table_dtype, ScalarOp::Greater, vec![ids, ids]);
    let shifted = elementwise(table_dtype, ScalarOp::Add, vec![ids, ids]);
    let wrapped = elementwise(
        indices_dtype,
        ScalarOp::Select,
        vec![negative, shifted, ids],
    );
    if escapes {
        elementwise(table_dtype, ScalarOp::Negate, vec![ids]);
    }
    let Op::Elementwise { operands, .. } = &mut program[2] else {
        unreachable!("the gathered program ends in its negate");
    };
    let (_, IndexMap::Computed { indices, .. }) = &mut operands[0] else {
        unreachable!("the negate reads the table through computed indices");
    };
    *indices = wrapped;
    program
}
