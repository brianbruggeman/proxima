//! Exercise the checkpoint import through Omega's normal plan and execution APIs.
#![cfg(all(feature = "metal", target_os = "macos"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]
use proxima_numeric::{DType, NumericPolicy};
use proxima_tensor::{
    Extent, IndexMap, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp, append, map,
};
fn build(rows: u32, k: u32, tokens: u32, experts: Option<u32>) -> (Vec<Op>, NodeId) {
    let mut program = Vec::new();
    let mut shape = vec![Extent::Static(rows), Extent::Static(k)];
    if let Some(count) = experts {
        shape.insert(0, Extent::Static(count));
    }
    let weights = append(
        &mut program,
        Op::Input {
            dtype: DType::UINT8,
            shape,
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
    let sum = append_product(&mut program, weights, activation, tokens, experts.is_some());
    (program, sum)
}

fn append_product(
    program: &mut Vec<Op>,
    weights: NodeId,
    activation: NodeId,
    tokens: u32,
    routed: bool,
) -> NodeId {
    let mut base = map::projection(3, &[1, 2]);
    let weight_map = if routed {
        base.axes.insert(0, map::AxisIndex::default());
        IndexMap::Computed {
            indices: append(
                program,
                Op::Input {
                    dtype: DType::INT32,
                    shape: vec![Extent::Static(tokens)],
                    name: None,
                },
            ),
            index_map: map::projection(3, &[0]),
            base,
            gathered_dim: 0,
        }
    } else {
        IndexMap::Affine(base)
    };
    let product = append(
        program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (weights, weight_map),
                (activation, IndexMap::Affine(map::projection(3, &[0, 2]))),
            ],
            name: None,
        },
    );
    append(
        program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: Some("affine_import".into()),
        }),
    )
}
#[test]
fn routed_affine_sweep_preserves_all_six_bit_positions() {
    for columns in [256, 512] {
        check_routed_sweep(columns, 6);
        check_routed_sweep(columns, 8);
    }
}

fn check_routed_sweep(columns: usize, bits: usize) {
    use proxima_numeric::{NumericFormat, block_layout::BlockLayout};
    let DType::Layout(scale) = DType::BFLOAT16 else {
        unreachable!()
    };
    let layout = BlockLayout::group_affine(bits as u8, 128, scale).unwrap();
    // One bit per output row, one expert per bit position.
    // Distinct odd activations identify every column across headers.
    let mut weights = Vec::new();
    for bit in 0..bits {
        for column in 0..columns {
            for group in 0..columns / 128 {
                // Alternate +1/-1 group bias so omitting or repeating a
                // lane's activation sum is visible even with sparse codes.
                let sign = if group % 2 == 0 { 0x3f } else { 0xbf };
                weights.extend([0x80, 0x3f, 0x80, sign]);
                let mut payload = vec![0u8; 16 * bits];
                if column / 128 == group {
                    let offset = column % 128 * bits + bit;
                    payload[offset / 8] = 1 << (offset % 8);
                }
                weights.extend(payload);
            }
        }
    }
    let routes: Vec<i32> = (0..bits).map(|i| ((i * 5 + 1) % bits) as i32).collect();
    let activations: Vec<_> = (0..bits * columns).map(|i| (2 * i + 1) as f32).collect();
    let args = [
        QuantizedBlock::Packed {
            codec: NumericFormat::Block(layout),
            bytes: &weights,
        },
        QuantizedBlock::Float32(&activations),
        QuantizedBlock::Int32(&routes),
    ];
    let (ops, out) = build(
        columns as u32,
        columns as u32,
        bits as u32,
        Some(bits as u32),
    );
    let plan = omega::plan(&ops, &[], &args, &[out], NumericPolicy::llama_relaxed()).unwrap();
    let result = omega::execute_plan(&plan, &args).unwrap();
    assert_eq!(result.root().len(), activations.len());
    for (row, &expert) in routes.iter().enumerate() {
        let start = row * columns;
        let bias: f32 = activations[start..start + columns]
            .chunks_exact(128)
            .enumerate()
            .map(|(group, chunk)| {
                let sum = chunk.iter().sum::<f32>();
                if group % 2 == 0 { sum } else { -sum }
            })
            .sum();
        for i in start..start + columns {
            assert_eq!(
                result.root()[i],
                activations[i] * (1u32 << expert) as f32 + bias
            );
        }
    }
    eprintln!(
        "VERIFY-PASS: Metal recovered {} routed bit positions across {} {bits}-bit affine groups",
        columns * bits,
        columns / 128
    );
}
