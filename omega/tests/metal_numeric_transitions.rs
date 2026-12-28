//! Exercise producer, reduction and residual storage together on a real device.
//! Exact operands isolate buffer layout errors from arithmetic rounding.
#![cfg(all(feature = "metal", target_os = "macos"))]
#![allow(clippy::expect_used)]

use proxima_numeric::{DType, NumericFormat, NumericPolicy, float_layout_codec};
use proxima_tensor::{
    Extent, IndexMap, Keep, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp, append, projection,
};

fn scalars() -> impl Iterator<Item = DType> {
    let host = NumericFormat::host_element();
    core::iter::once(host)
        .chain(NumericFormat::ALL.into_iter().filter(move |f| *f != host))
        .filter_map(|format| match format {
            NumericFormat::Scalar(layout) if layout.is_float() => {
                float_layout_codec::layout_supported(&layout).expect("registered scalar codec");
                Some(DType::Layout(layout))
            }
            _ => None,
        })
}

fn round(
    value: proxima_numeric::decode::HostElement,
    dtype: DType,
) -> proxima_numeric::decode::HostElement {
    let DType::Layout(layout) = dtype else {
        unreachable!()
    };
    float_layout_codec::decode(float_layout_codec::encode(value, layout), layout)
}

#[test]
fn every_scalar_transition_preserves_reduction_and_residual_values() {
    let count = scalars().count();
    assert!(count > 1);
    let mut runs = 0;
    let mut fused = 0;
    // Include partial, exact and overfull SIMD groups and a long cooperative fold.
    const WIDTHS: [u32; 5] = [3, 31, 32, 33, 2048];
    for input in scalars() {
        for fold in scalars() {
            for residual in scalars() {
                for width in WIDTHS {
                    let mut program = Vec::new();
                    let shape = vec![Extent::Static(2), Extent::Static(width)];
                    let rows = append(
                        &mut program,
                        Op::Input {
                            dtype: input,
                            shape,
                            name: None,
                        },
                    );
                    let bias = append(
                        &mut program,
                        Op::Input {
                            dtype: residual,
                            shape: vec![Extent::Static(2)],
                            name: None,
                        },
                    );
                    // Some layouts support storage only. Accumulate in the
                    // registry's host element and narrow at the output in that case.
                    let accumulator = if fold.accumulates_in_place() {
                        fold
                    } else {
                        NumericFormat::host_element()
                            .to_dtype()
                            .expect("host scalar")
                    };
                    let reduced = append(
                        &mut program,
                        Op::Reduce(Reduce {
                            dtype: accumulator,
                            body: ScalarOp::Add,
                            init: ReduceInit::Zero,
                            operand: rows,
                            in_map: IndexMap::Affine(projection(2, &[0, 1])),
                            out_map: IndexMap::Affine(projection(2, &[0])),
                            keep: Keep::Reduce,
                            name: None,
                        }),
                    );
                    let identity = || IndexMap::Affine(projection(1, &[0]));
                    let output = append(
                        &mut program,
                        Op::Elementwise {
                            dtype: fold,
                            body: ScalarOp::Add,
                            operands: vec![(reduced, identity()), (bias, identity())],
                            name: None,
                        },
                    );
                    let width = width as usize;
                    let mut data = vec![0.0; width * 2];
                    data[width - 1] = 1.0;
                    data[width] = -1.0;
                    let add = [1.0, 2.0];
                    let blocks = [
                        QuantizedBlock::from(data.as_slice()),
                        QuantizedBlock::from(add.as_slice()),
                    ];
                    let plan =
                        omega::plan(&program, &[], &blocks, &[output], NumericPolicy::default())
                            .expect("plan mixed scalar reduction");
                    let steps = plan.kernel_keys().expect("fold keys").len();
                    if fold == accumulator {
                        assert_eq!(
                            steps,
                            if residual == fold { 1 } else { 2 },
                            "{input:?} -> {fold:?} + {residual:?}"
                        );
                    }
                    fused += usize::from(steps == 1);
                    // Reuse the same plan with different producer and residual bytes.
                    for sign in [1.0, -1.0] {
                        data[width - 1] = sign;
                        data[width] = -sign;
                        let add = [sign, 2.0 * sign];
                        let replay = [
                            QuantizedBlock::from(data.as_slice()),
                            QuantizedBlock::from(add.as_slice()),
                        ];
                        let actual = omega::execute_plan(&plan, &replay).expect("run on Metal");
                        let expected = core::array::from_fn::<_, 2, _>(|row| {
                            let sum = data[row * width..(row + 1) * width]
                                .iter()
                                .map(|&x| round(x, input))
                                .sum();
                            round(round(sum, accumulator) + round(add[row], residual), fold)
                        });
                        assert_eq!(
                            actual.root(),
                            expected,
                            "{input:?} -> {fold:?} + {residual:?}, width {width}"
                        );
                        runs += 1;
                    }
                }
            }
        }
    }
    assert_eq!(runs, 2 * WIDTHS.len() * count.pow(3));
    assert!(fused > 0 && fused < runs / 2);
    eprintln!("Metal checked {runs} reductions across {count} scalar layouts, {fused} fused plans");
}
