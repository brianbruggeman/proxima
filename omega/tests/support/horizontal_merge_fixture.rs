use core::mem::size_of;

use objc2_metal::MTLBuffer;
use proxima_gguf::quant::q4_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
use proxima_numeric::codec::Codec;
use proxima_tensor::test_support::Lcg;
use proxima_tensor::{Extent, IndexMap, Keep, NodeId, Op, Reduce, ReduceInit, ScalarOp, append, projection};
use proxima_numeric::{DType, NumericPolicy};

pub const ROUNDS: usize = 8;
pub const IN_DIM: usize = 2048;
pub const OUT_DIM: usize = 512;

pub fn random_vec(seed: u64, count: usize) -> Vec<f32> {
    let mut lcg = Lcg(seed);
    (0..count).map(|_| lcg.next_unit()).collect()
}

/// `Multiply`-then-`Add`, weight declared `[in_dim, out_dim]` -- the same
/// reduction-axis-first convention `q4k_matmul_layout.rs`'s own
/// `matmul_program` uses, so this fixture's byte layout is proven correct by
/// a test already in this suite rather than a fresh, unverified convention.
pub fn append_matvec(program: &mut Vec<Op>, weight: NodeId, activation: NodeId) -> NodeId {
    let product = append(
        program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (weight, IndexMap::Affine(projection(2, &[1, 0]))),
                (activation, IndexMap::Affine(projection(2, &[1]))),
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
            in_map: IndexMap::Affine(projection(2, &[0, 1])),
            out_map: IndexMap::Affine(projection(2, &[0])),
            keep: Keep::Reduce,
            name: None,
        }),
    )
}

pub fn pack_rows(rows: &[Vec<f32>]) -> Vec<u8> {
    let blocks_per_row = IN_DIM / QK_K;
    let mut packed = vec![0u8; rows.len() * blocks_per_row * BLOCK_BYTES];
    for (row, row_packed) in rows
        .iter()
        .zip(packed.chunks_exact_mut(blocks_per_row * BLOCK_BYTES))
    {
        quantize(row, row_packed).expect("IN_DIM is a whole multiple of QK_K");
    }
    packed
}

pub fn expected_output(packed: &[u8], activation: &[f32]) -> Vec<f32> {
    let blocks_per_row = IN_DIM / QK_K;
    let mut expected = Vec::with_capacity(OUT_DIM);
    for row_packed in packed.chunks_exact(blocks_per_row * BLOCK_BYTES) {
        let mut row = vec![0.0f32; IN_DIM];
        dequantize(row_packed, &mut row).expect("packed row dequantizes");
        expected.push(
            row.iter()
                .zip(activation.iter())
                .map(|(weight, value)| weight * value)
                .sum(),
        );
    }
    expected
}

pub unsafe fn write_placed_buffer(buffer: &omega::PlacedBuffer, offset: usize, bytes: &[u8]) {
    let pointer = buffer.contents();
    // SAFETY: `buffer` is `storageModeShared` (`allocate_placed_buffer`'s own
    // contract) and the caller sized it to hold `offset + bytes.len()`.
    unsafe {
        core::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            pointer.as_ptr().cast::<u8>().add(offset),
            bytes.len(),
        );
    }
}

/// The whole synthetic fixture: `ROUNDS` independent matvecs, all inputs and
/// outputs caller-placed so this proves the SAME shape a real merge would
/// see (weight/activation/output buffer identity) rather than one this
/// harness's own defaults happen to produce. Returns the plan, every
/// placement, and the per-round expected (independent-reference) output so
/// both the merged and unmerged path reuse one fixture.
pub struct Fixture {
    pub plan: omega::Plan,
    pub weight_buffer: omega::PlacedBuffer,
    pub activation_buffer: omega::PlacedBuffer,
    pub output_buffer: omega::PlacedBuffer,
    pub activation_node: NodeId,
    pub weight_nodes: Vec<NodeId>,
    pub weight_names: Vec<String>,
    pub output_nodes: Vec<NodeId>,
    pub expected: Vec<Vec<f32>>,
}

pub fn build_fixture() -> Fixture {
    let mut program = Vec::new();
    // weight nodes declared BEFORE the activation node -- `q4k_matmul_layout.rs`'s
    // own `matmul_program` convention this fixture's doc already claims to
    // follow. `build_merged_dispatch` hardcodes `bound.operands()[0]` as the
    // weight and `[1]` as the activation (`omega/src/metal.rs:1096-1097`);
    // declaring activation first gave every weight a HIGHER `NodeId` than
    // the activation, which silently swapped that positional assumption and
    // made every merge candidate fail `packed_operands.contains_key` --
    // `metal-horizontal-merge` never merged anything, always falling
    // through to 8 ordinary dispatches regardless of the feature.
    let weight_nodes: Vec<NodeId> = (0..ROUNDS)
        .map(|round| {
            append(
                &mut program,
                Op::Input {
                    dtype: DType::UINT8,
                    shape: vec![
                        Extent::Static(IN_DIM as u32),
                        Extent::Static(OUT_DIM as u32),
                    ],
                    name: Some(format!("weight_{round}")),
                },
            )
        })
        .collect();
    let activation_node = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(IN_DIM as u32)],
            name: Some("activation".into()),
        },
    );
    let output_nodes: Vec<NodeId> = weight_nodes
        .iter()
        .map(|&weight| append_matvec(&mut program, weight, activation_node))
        .collect();

    let activation = random_vec(97, IN_DIM);
    let mut placed_input_nodes = vec![activation_node];
    placed_input_nodes.extend(weight_nodes.iter().copied());

    // A placed node's own `QuantizedBlock` content is never read (the real
    // bytes come from the placement below) -- naming it here is the ONLY way
    // to mark a placed weight `Q4K`-packed rather than the placement path's
    // own `Float32` default (`resolve_named_blocks_with_placed_nodes`'s own
    // doc): `prepare`'s dtype gate and the operand format stamped at bind
    // both key off this codec tag, not off the placement. `execute_plan_named_with_placements`
    // needs the SAME pairing again on every call (its own `blocks` array is
    // rebuilt fresh, not cached on the `Plan`), so `weight_names` travels in
    // the fixture and `Fixture::named` rebuilds this exact list.
    let weight_names: Vec<String> = (0..ROUNDS).map(|round| format!("weight_{round}")).collect();
    let mut named: Vec<(&str, proxima_tensor::QuantizedBlock<'_>)> =
        vec![("activation", proxima_tensor::QuantizedBlock::Float32(&[]))];
    named.extend(weight_names.iter().map(|name| {
        (
            name.as_str(),
            proxima_tensor::QuantizedBlock::Packed {
                codec: Codec::Q4K,
                bytes: &[],
            },
        )
    }));

    let plan = omega::plan_named_with_placed_inputs(
        &program,
        &[],
        &named,
        &output_nodes,
        NumericPolicy::default(),
        &placed_input_nodes,
        true,
    )
    .expect("plans the eight independent matvecs");

    let weight_bytes_per_round = (IN_DIM / QK_K) * BLOCK_BYTES * OUT_DIM;
    let weight_buffer = omega::allocate_placed_buffer(weight_bytes_per_round * ROUNDS)
        .expect("allocates one shared weight buffer for all eight rounds");
    let activation_buffer = omega::allocate_placed_buffer(IN_DIM * size_of::<f32>())
        .expect("allocates the activation buffer");
    let output_buffer = omega::allocate_placed_buffer(OUT_DIM * size_of::<f32>() * ROUNDS)
        .expect("allocates one shared output buffer for all eight rounds");

    unsafe {
        write_placed_buffer(
            &activation_buffer,
            0,
            core::slice::from_raw_parts(
                activation.as_ptr().cast::<u8>(),
                core::mem::size_of_val(activation.as_slice()),
            ),
        );
    }

    let mut expected = Vec::with_capacity(ROUNDS);
    for round in 0..ROUNDS {
        let rows: Vec<Vec<f32>> = (0..OUT_DIM)
            .map(|row| random_vec(1_000_000 + round as u64 * 10_000 + row as u64, IN_DIM))
            .collect();
        let packed = pack_rows(&rows);
        assert_eq!(
            packed.len(),
            weight_bytes_per_round,
            "fixture's own byte-length arithmetic"
        );
        unsafe {
            write_placed_buffer(&weight_buffer, round * weight_bytes_per_round, &packed);
        }
        // proves the WRITE side of this fixture, independent of the GPU
        // read this test's own assertion exercises below -- a host-side
        // readback of the exact bytes just written, at this round's own
        // offset.
        unsafe {
            let readback = core::slice::from_raw_parts(
                weight_buffer
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(round * weight_bytes_per_round),
                packed.len(),
            );
            assert_eq!(
                readback,
                packed.as_slice(),
                "fixture wrote the wrong bytes at round {round}'s own offset"
            );
        }
        expected.push(expected_output(&packed, &activation));
    }

    Fixture {
        plan,
        weight_buffer,
        activation_buffer,
        output_buffer,
        activation_node,
        weight_nodes,
        weight_names,
        output_nodes,
        expected,
    }
}

impl Fixture {
    /// The same `(name, QuantizedBlock)` pairing `build_fixture` planned
    /// with -- `execute_plan_named_with_placements` needs it EVERY call, not
    /// just at plan time, to size its own per-call `blocks` array
    /// (`resolve_named_blocks_with_placed_inputs`'s own zip against
    /// `block_nodes`); the content is still never read for a placed node.
    pub fn named(&self) -> Vec<(&str, proxima_tensor::QuantizedBlock<'_>)> {
        let mut named: Vec<(&str, proxima_tensor::QuantizedBlock<'_>)> =
            vec![("activation", proxima_tensor::QuantizedBlock::Float32(&[]))];
        named.extend(self.weight_names.iter().map(|name| {
            (
                name.as_str(),
                proxima_tensor::QuantizedBlock::Packed {
                    codec: Codec::Q4K,
                    bytes: &[],
                },
            )
        }));
        named
    }

    pub fn input_placements(&self) -> Vec<(NodeId, &omega::PlacedBuffer, usize)> {
        let weight_bytes_per_round = (IN_DIM / QK_K) * BLOCK_BYTES * OUT_DIM;
        let mut placements = vec![(self.activation_node, &self.activation_buffer, 0)];
        placements.extend(
            self.weight_nodes
                .iter()
                .enumerate()
                .map(|(round, &node)| (node, &self.weight_buffer, round * weight_bytes_per_round)),
        );
        placements
    }

    pub fn output_placements(&self) -> Vec<(NodeId, &omega::PlacedBuffer, usize)> {
        self.output_nodes
            .iter()
            .enumerate()
            .map(|(round, &node)| {
                (
                    node,
                    &self.output_buffer,
                    round * OUT_DIM * size_of::<f32>(),
                )
            })
            .collect()
    }

    pub fn assert_outputs_match_reference(&self, relative_tolerance: f32) {
        for round in 0..ROUNDS {
            // `try_read_placed_buffer_f32` takes a byte offset, not an element
            // count -- round 0 (offset 0) hid this by coincidence.
            let actual = omega::try_read_placed_buffer_f32(
                &self.output_buffer,
                round * OUT_DIM * size_of::<f32>(),
                OUT_DIM,
            )
            .expect("each round's output row lies inside the output buffer");
            for (index, (&value, &reference)) in
                actual.iter().zip(self.expected[round].iter()).enumerate()
            {
                let scale = reference.abs().max(f32::MIN_POSITIVE);
                let relative = (value - reference).abs() / scale;
                assert!(
                    relative < relative_tolerance,
                    "round {round} row {index}: got={value} reference={reference} relative={relative}"
                );
            }
        }
    }
}
