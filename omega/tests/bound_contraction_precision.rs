use omega::bind_plan::{BindConfig, bind_plan, routed_contraction_input};
use proxima_numeric::block_layout::BlockLayout;
use proxima_numeric::{DType, FloatLayout, NumericFormat, NumericPolicy};
use proxima_tensor::QuantizedBlock;
use proxima_tensor::bind::LeafFormats;
use proxima_tensor::map::{self, IndexMap};
use proxima_tensor::{Executes, Extent, Keep, NodeId, Op, Reduce, ReduceInit, ScalarOp, spec};

#[test]
fn routed_contraction_keeps_the_bound_producer_precision() {
    let input = |dtype, dims: &[u32]| Op::Input {
        dtype,
        shape: dims.iter().copied().map(Extent::Static).collect(),
        name: None,
    };
    let packed_layout = BlockLayout::Q5_K;
    let source = packed_layout.scale.layout;
    let product_layout = FloatLayout {
        exponent_bits: 8,
        mantissa_bits: 23,
        ..source
    };

    let output_dtype = DType::Layout(product_layout);
    let mut program = vec![
        input(output_dtype, &[3, 16, 8]),
        input(output_dtype, &[2]),
        input(DType::Layout(source), &[2, 16]),
    ];
    let product = spec::gathered_expert_product(&mut program, NodeId(0), NodeId(1), NodeId(2));
    let Op::Elementwise { dtype, .. } = &mut program[product.0 as usize] else {
        panic!("the gathered product is elementwise");
    };
    *dtype = output_dtype;
    let output = NodeId(program.len() as u32);
    program.push(Op::Reduce(Reduce {
        dtype: output_dtype,
        body: ScalarOp::Add,
        init: ReduceInit::Zero,
        operand: product,
        in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
        out_map: IndexMap::Affine(map::projection(3, &[0, 2])),
        keep: Keep::Reduce,
        name: None,
    }));
    let shapes = proxima_tensor::infer(&program, &[]).expect("routed product infers");
    let packed_format = NumericFormat::ALL
        .into_iter()
        .find(|format| format.block_layout() == Some(packed_layout))
        .expect("the packed layout is one of the described formats");
    let blocks = [QuantizedBlock::Packed {
        codec: packed_format,
        bytes: &[],
    }];
    let formats = LeafFormats::from_blocks(&program, &blocks);
    let strict = NumericPolicy::bit_exact();
    let bound = bind_plan(
        &program,
        &shapes,
        &[output],
        &BindConfig::new(strict, true, &formats),
        &Executes::CPU,
    )
    .expect("routed product binds");
    let contraction = bound
        .resolved
        .iter()
        .find(|op| op.node == output)
        .expect("reduce");
    let (slot, input) = bound
        .routed_input(contraction)
        .expect("plain routed activation");
    assert_eq!(contraction.operands()[slot].0, NodeId(2));
    assert_eq!(input.source(), source);
    assert_eq!(contraction.dtype, output_dtype);
    // Exercise the compiled layout registry, including the absence of a request.
    // Rounding permission alone must never force conversion.
    for rounding in [false, true] {
        let policy = bound.policy.with_input_rounding(rounding);
        let (actual_slot, input) =
            routed_contraction_input(contraction, &bound.operand_dtypes, policy).unwrap();
        assert_eq!(actual_slot, slot);
        assert_eq!(input.stage(None), source);
        for requested in proxima_numeric::float_layout::HARDWARE {
            let allowed = rounding || source.is_identity_of(&requested);
            assert_eq!(input.accepts(requested), allowed);
            assert_eq!(
                input.stage(Some(requested)),
                if allowed { requested } else { source },
                "rounding={rounding}, source={source:?}, requested={requested:?}"
            );
            assert_eq!(input.stage(None), source);
        }
    }
}
