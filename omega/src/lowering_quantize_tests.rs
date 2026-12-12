use proxima_numeric::{DType, NumericPolicy, ScaleArithmetic};
use proxima_numeric::block_layout::BlockLayout;
use proxima_numeric::float_layout::HARDWARE;
use proxima_tensor::{BoundOp, BoundOpKind, Executes, Layout, NodeId};

use crate::lowering::lower;
use crate::msl::attn_golden_tests::attention_op;

fn quantize_op(layout: BlockLayout, base: i64, last_stride: i64) -> BoundOp {
    BoundOp::new(
        NodeId(1),
        DType::Layout(layout.element.code),
        vec![72],
        BoundOpKind::BlockQuantize {
            operands: vec![(
                NodeId(0),
                Layout {
                    base,
                    strides: vec![32, last_stride].into(),
                },
                None,
                None,
            )],
            layout: Box::new(layout),
            arithmetic: ScaleArithmetic::Quotient,
        },
    )
}

#[test]
fn block_quantize_schedule_writes_groups_and_width_for_an_admitted_layout_and_each_refusal_kind() {
    let width_facts = Executes::BASE.with_block_quantize_width(Some(256));

    let mut admitted = vec![quantize_op(BlockLayout::Q8_1, 0, 1)];
    lower(&mut admitted, NumericPolicy::llama_relaxed(), &width_facts);
    assert_eq!(admitted[0].quantize_groups, Some(2), "72 bytes over 36-byte blocks, one run");
    assert_eq!(admitted[0].quantize_block_width, Some(256));
    assert_eq!(admitted[0].quantize_refusal, None);

    let mut unserved = vec![quantize_op(BlockLayout::Q8_0, 0, 1)];
    lower(&mut unserved, NumericPolicy::llama_relaxed(), &width_facts);
    assert_eq!(unserved[0].quantize_refusal, Some("block_quantize_layout"));
    assert_eq!(unserved[0].quantize_groups, None);
    assert_eq!(unserved[0].quantize_block_width, None);

    let widest_word = HARDWARE.iter().copied().max_by_key(|row| row.width()).expect("the hardware table is not empty");
    let wide_word = width_facts.with_word_layout(Some(widest_word));
    let mut unworded = vec![quantize_op(BlockLayout::Q8_1, 0, 1)];
    lower(&mut unworded, NumericPolicy::llama_relaxed(), &wide_word);
    assert_eq!(
        unworded[0].quantize_refusal,
        Some("block_quantize_block_bytes_not_word_sized"),
        "36 bytes is not a whole number of the widest hardware word"
    );
    assert_eq!(unworded[0].quantize_groups, None);

    let mut undense = vec![quantize_op(BlockLayout::Q8_1, 1, 1)];
    lower(&mut undense, NumericPolicy::llama_relaxed(), &width_facts);
    assert_eq!(undense[0].quantize_refusal, Some("block_quantize_source_not_dense"));
    assert_eq!(undense[0].quantize_groups, None);

    let mut other = vec![attention_op(9, 4, 128, 0, 1, i64::MIN)];
    lower(&mut other, NumericPolicy::llama_relaxed(), &width_facts);
    assert_eq!(other[0].quantize_groups, None, "a non-BlockQuantize op writes nothing");
    assert_eq!(other[0].quantize_block_width, None);
    assert_eq!(other[0].quantize_refusal, None);
}
