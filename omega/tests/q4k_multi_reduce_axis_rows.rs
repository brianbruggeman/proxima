//! PROXNUM-775: a Q4_K contraction whose weight map permutes its reduce axes
//! and carries a size-1 axis (`blk.0.ssm_out` of the OCR model) against the
//! CPU oracle and an independent f64 dequantize-and-dot, at 1..4 tokens, with
//! the lowered `BoundOp` fields Metal's facts write printed beside each result.
//!
//! Iteration space `[tokens, 1, 16, 128, 1024]`: the activation reads
//! `[a0, a1, a2, a3]`, the weight reads `[a2, a1, a3, a4]` through a
//! `x1.0` constant, the reduce folds `a1, a2, a3` (K = 2048) into `[a0, a4]`.

#![cfg(all(feature = "metal", target_os = "macos"))]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]

use omega::EmitError;
use omega::backend::{GpuDriver, device_facts};
use omega::bind_plan::{bind_inputs, bind_lowered};
use omega::msl::GroupedGemmFormats;
use proxima_gguf::quant::q4_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
use proxima_numeric::codec::Codec;
use proxima_numeric::{DType, NumericPolicy};
use proxima_tensor::bind::LeafFormats;
use proxima_tensor::test_support::Lcg;
use proxima_tensor::{
    AxisTerm, BoundOp, BoundOpKind, ContractionForm, Extent, IndexMap, Keep, NodeId, Op,
    QuantizedBlock, Reduce, ReduceInit, ScalarOp, TensorError, affine, append, projection,
};

#[path = "support/grouped_gemm_oracle.rs"]
mod grouped_gemm_oracle;

use grouped_gemm_oracle::{rounded_through, staged_operands};

const HEADS: u32 = 16;
const HEAD_DIM: u32 = 128;
const K: usize = (HEADS * HEAD_DIM) as usize;
const N: usize = 1024;

/// `unit` keeps the size-1 axis at position 1; `in_order` reads the weight `[a1, a2, a3, a4]`
/// instead of `[a2, a1, a3, a4]`; `chain` builds the activation as nodes 159..161 of the model
/// (a gated RMS-norm product over leaves) instead of one leaf.
#[derive(Clone, Copy, Debug)]
struct Variant {
    unit: bool,
    in_order: bool,
    chain: bool,
}

const REAL: Variant = Variant {
    unit: true,
    in_order: false,
    chain: true,
};

#[derive(Clone, Copy, Debug)]
enum Weight {
    Q4K,
    Dense,
}

fn random_vec(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut lcg = Lcg(seed);
    (0..count)
        .map(|_| (lcg.next_unit() * 2.0 - 1.0) * scale)
        .collect()
}

fn tokens_extent() -> Extent {
    Extent::Symbolic(0)
}

fn leaf(program: &mut Vec<Op>, shape: Vec<Extent>) -> NodeId {
    append(
        program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape,
            name: None,
        },
    )
}

fn ones(program: &mut Vec<Op>, shape: &[u32]) -> NodeId {
    append(
        program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: shape.iter().map(|&extent| Extent::Static(extent)).collect(),
            value: 1.0,
        },
    )
}

fn multiply(program: &mut Vec<Op>, operands: Vec<(NodeId, IndexMap)>) -> NodeId {
    append(
        program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands,
            name: None,
        },
    )
}

fn reduce_to(program: &mut Vec<Op>, operand: NodeId, rank: u16, kept: &[u16]) -> NodeId {
    let all: Vec<u16> = (0..rank).collect();
    append(
        program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand,
            in_map: IndexMap::Affine(projection(rank, &all)),
            out_map: IndexMap::Affine(projection(rank, kept)),
            keep: Keep::Reduce,
            name: None,
        }),
    )
}

fn ids(rank: u16) -> IndexMap {
    let all: Vec<u16> = (0..rank).collect();
    IndexMap::Affine(projection(rank, &all))
}

fn pick(rank: u16, axes: &[u16]) -> IndexMap {
    IndexMap::Affine(projection(rank, axes))
}

fn extents(values: &[Extent]) -> Vec<Extent> {
    values.to_vec()
}

/// Leaves for the activation, in program order after the weight: one `[T,(1),16,128]`, or
/// `n149 [T,128,16,(1)]`, `n158 [T,16,(1)]`, `n29 [128]`, `n51 [T,2048]`.
fn activation_sizes(variant: Variant, tokens: usize) -> Vec<usize> {
    if variant.chain {
        vec![
            tokens * K,
            tokens * HEADS as usize,
            HEAD_DIM as usize,
            tokens * K,
        ]
    } else {
        vec![tokens * K]
    }
}

fn activation_inputs(variant: Variant, tokens: usize) -> Vec<Vec<f32>> {
    activation_sizes(variant, tokens)
        .into_iter()
        .enumerate()
        .map(|(slot, count)| random_vec(9_000 + 10 * tokens as u64 + slot as u64, count, 1.0))
        .collect()
}

/// The `[T, K]` activation the contraction effectively reads, computed on the host.
fn effective_activation(variant: Variant, inputs: &[Vec<f32>], tokens: usize) -> Vec<f32> {
    if !variant.chain {
        return inputs[0].clone();
    }
    let (heads, dim) = (HEADS as usize, HEAD_DIM as usize);
    let mut out = vec![0.0f32; tokens * K];
    for token in 0..tokens {
        for head in 0..heads {
            for index in 0..dim {
                let gated = inputs[0][(token * dim + index) * heads + head]
                    * inputs[1][token * heads + head];
                let normed = gated * inputs[2][index];
                out[token * K + head * dim + index] =
                    normed * inputs[3][token * K + head * dim + index];
            }
        }
    }
    out
}

fn build_activation(program: &mut Vec<Op>, variant: Variant) -> NodeId {
    let unit = u16::from(variant.unit);
    let rank = 3 + unit;
    let (heads_axis, dim_axis) = (1 + unit, 2 + unit);
    let tokens = tokens_extent();
    let unit_extent: Vec<Extent> = if variant.unit {
        vec![Extent::Static(1)]
    } else {
        vec![]
    };
    if !variant.chain {
        let shape = [
            vec![tokens],
            unit_extent,
            vec![Extent::Static(HEADS), Extent::Static(HEAD_DIM)],
        ]
        .concat();
        return leaf(program, shape);
    }
    let n149 = leaf(
        program,
        [
            vec![tokens, Extent::Static(HEAD_DIM), Extent::Static(HEADS)],
            unit_extent.clone(),
        ]
        .concat(),
    );
    let n158 = leaf(
        program,
        [vec![tokens, Extent::Static(HEADS)], unit_extent.clone()].concat(),
    );
    let n29 = leaf(program, vec![Extent::Static(HEAD_DIM)]);
    let n51 = leaf(program, vec![tokens, Extent::Static(K as u32)]);
    let mut gate_axes = vec![0, 2];
    if variant.unit {
        gate_axes.push(3);
    }
    let n159 = multiply(
        program,
        vec![(n149, ids(rank)), (n158, pick(rank, &gate_axes))],
    );
    let n160 = multiply(program, vec![(n159, ids(rank)), (n29, pick(rank, &[1]))]);
    let ones_shape: Vec<u32> = if variant.unit {
        vec![HEADS, 1, HEAD_DIM]
    } else {
        vec![HEADS, HEAD_DIM]
    };
    let n66 = ones(program, &ones_shape);
    let ones_axes: Vec<u16> = (1..rank).collect();
    let mut terms = vec![
        AxisTerm::scaled(1, HEAD_DIM as i32),
        AxisTerm::scaled(dim_axis, 1),
    ];
    if variant.unit {
        terms.insert(0, AxisTerm::scaled(2, K as i32));
    }
    let n70 = multiply(
        program,
        vec![
            (
                n51,
                IndexMap::Affine(affine(rank, &[(&[AxisTerm::scaled(0, 1)], 0), (&terms, 0)])),
            ),
            (n66, pick(rank, &ones_axes)),
        ],
    );
    let mut normed_axes = vec![0, dim_axis, heads_axis];
    let mut gated_axes = vec![0, heads_axis];
    if variant.unit {
        normed_axes.push(1);
        gated_axes.push(1);
    }
    gated_axes.push(dim_axis);
    multiply(
        program,
        vec![
            (n160, pick(rank, &normed_axes)),
            (n70, pick(rank, &gated_axes)),
        ],
    )
}

/// Weight leaf `[K, N]` first (graph order; packed bytes are N rows of K), then the activation.
fn build_program(variant: Variant) -> (Vec<Op>, NodeId) {
    let mut program = Vec::new();
    let weight = leaf(
        &mut program,
        extents(&[Extent::Static(K as u32), Extent::Static(N as u32)]),
    );
    let act = build_activation(&mut program, variant);
    let (heads, dim_stride, row_stride) = (HEADS, HEAD_DIM as i32, K as i32);
    let _ = heads;
    let (rank, spread) = if variant.unit {
        let (shape, head_axis, unit_axis): ([u32; 3], u16, u16) = if variant.in_order {
            ([1, HEADS, HEAD_DIM], 1, 0)
        } else {
            ([HEADS, 1, HEAD_DIM], 0, 1)
        };
        let scale = ones(&mut program, &shape);
        let terms = [
            AxisTerm::scaled(unit_axis, row_stride),
            AxisTerm::scaled(head_axis, dim_stride),
            AxisTerm::scaled(2, 1),
        ];
        let spread = multiply(
            &mut program,
            vec![
                (
                    weight,
                    IndexMap::Affine(affine(4, &[(&terms, 0), (&[AxisTerm::scaled(3, 1)], 0)])),
                ),
                (scale, pick(4, &[0, 1, 2])),
            ],
        );
        (
            5,
            (
                spread,
                if variant.in_order {
                    vec![1, 2, 3, 4]
                } else {
                    vec![2, 1, 3, 4]
                },
            ),
        )
    } else {
        let scale = ones(&mut program, &[HEADS, HEAD_DIM]);
        let terms = [AxisTerm::scaled(0, dim_stride), AxisTerm::scaled(1, 1)];
        let spread = multiply(
            &mut program,
            vec![
                (
                    weight,
                    IndexMap::Affine(affine(3, &[(&terms, 0), (&[AxisTerm::scaled(2, 1)], 0)])),
                ),
                (scale, pick(3, &[0, 1])),
            ],
        );
        (4, (spread, vec![1, 2, 3]))
    };
    let act_axes: Vec<u16> = (0..rank - 1).collect();
    let product = multiply(
        &mut program,
        vec![
            (act, pick(rank, &act_axes)),
            (spread.0, pick(rank, &spread.1)),
        ],
    );
    let root = reduce_to(&mut program, product, rank, &[0, rank - 1]);
    (program, root)
}

struct Fixture {
    packed: Vec<u8>,
    dense_kn: Vec<f32>,
    deq_rows: Vec<Vec<f32>>,
}

/// Rows quantized through the crate's own `quantize`; `dense_kn` is the dequantized
/// values in the `[K, N]` graph order a dense leaf of the same op reads.
fn fixture() -> Fixture {
    let blocks_per_row = K / QK_K;
    let mut packed = vec![0u8; N * blocks_per_row * BLOCK_BYTES];
    let mut deq_rows = Vec::with_capacity(N);
    for (row, bytes) in packed
        .chunks_exact_mut(blocks_per_row * BLOCK_BYTES)
        .enumerate()
    {
        let values = random_vec(7_000 + row as u64, K, 0.1);
        quantize(&values, bytes).expect("K is a whole multiple of QK_K");
        let mut deq = vec![0.0f32; K];
        dequantize(bytes, &mut deq).expect("packed row dequantizes");
        deq_rows.push(deq);
    }
    let mut dense_kn = vec![0.0f32; K * N];
    for (row, deq) in deq_rows.iter().enumerate() {
        for (depth, value) in deq.iter().enumerate() {
            dense_kn[depth * N + row] = *value;
        }
    }
    Fixture {
        packed,
        dense_kn,
        deq_rows,
    }
}

fn reference(fixture: &Fixture, activation: &[f32], tokens: usize) -> Vec<f32> {
    (0..tokens)
        .flat_map(|token| {
            let row = &activation[token * K..(token + 1) * K];
            fixture.deq_rows.iter().map(move |deq| {
                row.iter()
                    .zip(deq)
                    .map(|(left, right)| f64::from(*left) * f64::from(*right))
                    .sum::<f64>() as f32
            })
        })
        .collect()
}

/// The fixture with each weight row rounded through the layout the tiled kernel stages it in.
fn weight_tile_staged(fixture: &Fixture, formats: &GroupedGemmFormats) -> Fixture {
    Fixture {
        packed: Vec::new(),
        dense_kn: Vec::new(),
        deq_rows: fixture
            .deq_rows
            .iter()
            .map(|row| rounded_through(row, formats.weight_tile))
            .collect(),
    }
}

fn packed_product_form(ops: &[BoundOp], packed: Option<Codec>) -> Option<ContractionForm> {
    ops.iter()
        .filter(|op| matches!(op.kind, BoundOpKind::Reduce { .. }))
        .find(|op| {
            packed.is_some_and(|format| op.operand_formats().any(|read| read == Some(format)))
        })
        .and_then(|op| op.contraction_form)
}

fn rel_l2(candidate: &[f32], oracle: &[f32]) -> f64 {
    let numerator: f64 = candidate
        .iter()
        .zip(oracle)
        .map(|(left, right)| (f64::from(*left) - f64::from(*right)).powi(2))
        .sum();
    let denominator: f64 = oracle.iter().map(|value| f64::from(*value).powi(2)).sum();
    (numerator / denominator.max(f64::MIN_POSITIVE)).sqrt()
}

fn max_abs(candidate: &[f32], oracle: &[f32]) -> f64 {
    candidate
        .iter()
        .zip(oracle)
        .map(|(left, right)| (f64::from(*left) - f64::from(*right)).abs())
        .fold(0.0, f64::max)
}

fn kind_name(op: &BoundOp) -> String {
    let text = format!("{:?}", op.kind);
    text.split(|ch: char| !ch.is_alphanumeric())
        .next()
        .unwrap_or("")
        .to_owned()
}

fn lowered_ops(
    program: &[Op],
    blocks: &[QuantizedBlock<'_>],
    root: NodeId,
    tokens: u64,
) -> (Vec<BoundOp>, NumericPolicy) {
    let facts = device_facts(GpuDriver::Metal, None).expect("metal facts open");
    let leaf_formats = LeafFormats::from_blocks(program, blocks);
    let (narrowed, config) = bind_inputs(
        program,
        (NumericPolicy::default(), None),
        (true, Some(true)),
        None,
        &leaf_formats,
        &facts,
    );
    let (bound, ..) = bind_lowered::<TensorError>(
        &narrowed,
        &[tokens],
        blocks,
        &[root],
        &config,
        &facts,
        |_| Ok(()),
    )
    .expect("program binds and lowers under metal's facts");
    (bound.resolved, bound.policy)
}

fn describe_lowering(label: &str, ops: &[BoundOp], policy: NumericPolicy) {
    for op in ops
        .iter()
        .filter(|op| matches!(op.kind, BoundOpKind::Reduce { .. }))
    {
        let formats: Vec<Option<Codec>> = op.operand_formats().collect();
        eprintln!(
            "LOWER {label} node={} kind={} extents={:?} formats={:?} packed_row_rows={:?} \
             activation_rows_per_fold={:?} packed_row_k_split={:?} packed_row_k_split_rows={:?} \
             packed_row_lane_run_bytes={:?} contraction_form={:?} reduce_lane_run={:?} \
             staged_matvec_rows={:?} reduce_folds_as_tree={} packed_row_refusal={:?}",
            op.node.0,
            kind_name(op),
            op.extents,
            formats,
            op.packed_row_rows,
            op.activation_rows_per_fold,
            op.packed_row_k_split,
            op.packed_row_k_split_rows,
            op.packed_row_lane_run_bytes,
            op.contraction_form,
            op.reduce_lane_run,
            op.staged_matvec_rows,
            op.reduce_folds_as_tree,
            op.packed_row_refusal,
        );
        eprintln!(
            "REDUCE_OPERANDS {label} node={} {:?}",
            op.node.0,
            op.operands()
        );
        #[cfg(feature = "instrument")]
        eprintln!(
            "CLASSIFY {label} node={} {:?}",
            op.node.0,
            omega::msl::diagnose_packed_row_block(op, &formats)
        );
        match omega::msl::emit(op, policy) {
            Ok(kernel) => eprintln!(
                "KERNEL {label} node={} entry={} grid={:?} source_bytes={}",
                op.node.0,
                kernel.entry,
                kernel.grid,
                kernel.source.len()
            ),
            Err(error) => eprintln!("KERNEL {label} node={} emit_error={error}", op.node.0),
        }
    }
    eprintln!(
        "OPS {label} {:?}",
        ops.iter()
            .map(|op| format!("{}:{}", op.node.0, kind_name(op)))
            .collect::<Vec<_>>()
    );
}

struct Measured {
    metal_vs_cpu: (f64, f64),
    metal_vs_ref: [f64; 2],
    cpu_vs_ref: f64,
    form: Option<ContractionForm>,
    metal_head: Vec<f32>,
    cpu_head: Vec<f32>,
    reduce_reads_packed: bool,
    elementwise_over_leaf: bool,
}

const WEIGHT_LEAF: NodeId = NodeId(0);

fn reduce_reads_packed(ops: &[BoundOp], packed: Option<Codec>) -> bool {
    packed.is_some_and(|format| {
        ops.iter()
            .filter(|op| matches!(op.kind, BoundOpKind::Reduce { .. }))
            .any(|op| op.operand_formats().any(|read| read == Some(format)))
    })
}

fn elementwise_over_leaf(ops: &[BoundOp]) -> bool {
    ops.iter()
        .filter(|op| matches!(op.kind, BoundOpKind::Elementwise { .. }))
        .any(|op| op.operands().iter().any(|operand| operand.0 == WEIGHT_LEAF))
}

#[cfg(feature = "instrument")]
fn install_recorder() {
    std::mem::forget(
        proxima_telemetry::export::install_console_recorder().expect("console recorder installs"),
    );
}

#[cfg(not(feature = "instrument"))]
fn install_recorder() {}

fn run_case(
    label: &str,
    variant: Variant,
    weight_kind: Weight,
    tokens: usize,
    fixture: &Fixture,
) -> Measured {
    run_case_or_refusal(label, variant, weight_kind, tokens, fixture)
        .expect("every reduce of the case emits")
}

/// `Err` carries the emit refusals of a case that lowered but was not run, beside whether any
/// standalone elementwise read the weight leaf.
fn run_case_or_refusal(
    label: &str,
    variant: Variant,
    weight_kind: Weight,
    tokens: usize,
    fixture: &Fixture,
) -> Result<Measured, (Vec<EmitError>, bool)> {
    install_recorder();
    let (program, root) = build_program(variant);
    let inputs = activation_inputs(variant, tokens);
    let weight_block = match weight_kind {
        Weight::Q4K => QuantizedBlock::Packed {
            codec: Codec::Q4K,
            bytes: &fixture.packed,
        },
        Weight::Dense => QuantizedBlock::Float32(&fixture.dense_kn),
    };
    let mut blocks = vec![weight_block];
    blocks.extend(inputs.iter().map(|values| QuantizedBlock::Float32(values)));
    let symbols = [tokens as u64];
    let shapes = proxima_tensor::infer(&program, &symbols).expect("program infers");
    eprintln!("SHAPES {label} tokens={tokens} {:?}", shapes.extents());
    let (ops, policy) = lowered_ops(&program, &blocks, root, tokens as u64);
    describe_lowering(label, &ops, policy);
    let refusals: Vec<EmitError> = ops
        .iter()
        .filter(|op| matches!(op.kind, BoundOpKind::Reduce { .. }))
        .filter_map(|op| omega::msl::emit(op, policy).err())
        .collect();
    if !refusals.is_empty() {
        return Err((refusals, elementwise_over_leaf(&ops)));
    }

    let plan = omega::plan(
        &program,
        &symbols,
        &blocks,
        &[root],
        NumericPolicy::default(),
    )
    .expect("metal plans the contraction");
    let metal = omega::execute_plan(&plan, &blocks).expect("metal runs the contraction");
    let cpu = proxima_tensor::cpu::evaluate_quantized_exact(&program, &symbols, &blocks, &[root])
        .expect("cpu oracle evaluates");
    let (metal_out, cpu_out) = (metal.root(), cpu.root());
    assert_eq!(metal_out.len(), tokens * N, "{label} metal output length");
    assert_eq!(cpu_out.len(), tokens * N, "{label} cpu output length");
    let effective = effective_activation(variant, &inputs, tokens);
    let expected = reference(fixture, &effective, tokens);
    let formats = GroupedGemmFormats::default();
    let (_, staged_activation) = staged_operands(&formats, &[], &effective);
    let staged_expected = reference(
        &weight_tile_staged(fixture, &formats),
        &staged_activation,
        tokens,
    );
    Ok(Measured {
        form: packed_product_form(&ops, blocks[0].format()),
        metal_vs_cpu: (rel_l2(metal_out, cpu_out), max_abs(metal_out, cpu_out)),
        metal_vs_ref: [
            rel_l2(metal_out, &expected),
            rel_l2(metal_out, &staged_expected),
        ],
        cpu_vs_ref: rel_l2(cpu_out, &expected),
        metal_head: metal_out[..4].to_vec(),
        cpu_head: cpu_out[..4].to_vec(),
        reduce_reads_packed: reduce_reads_packed(&ops, blocks[0].format()),
        elementwise_over_leaf: elementwise_over_leaf(&ops),
    })
}

fn print_row(label: &str, tokens: usize, measured: &Measured) {
    eprintln!(
        "RESULT {label} T={tokens} form={:?} metal_vs_cpu rel_l2={:.3e} max_abs={:.3e} | metal_vs_f64ref rel_l2={:.3e} | metal_vs_staged_ref rel_l2={:.3e} | cpu_vs_f64ref rel_l2={:.3e} | cpu[0..4]={:?} metal[0..4]={:?}",
        measured.form,
        measured.metal_vs_cpu.0,
        measured.metal_vs_cpu.1,
        measured.metal_vs_ref[0],
        measured.metal_vs_ref[1],
        measured.cpu_vs_ref,
        measured.cpu_head,
        measured.metal_head,
    );
}

#[test]
fn q4k_real_chain_matches_cpu_and_keeps_the_packed_weight_fused_at_every_token_count() {
    let fixture = fixture();
    for tokens in 1..=4 {
        let measured = run_case("q4k-real-chain", REAL, Weight::Q4K, tokens, &fixture);
        print_row("q4k-real-chain", tokens, &measured);
        assert!(
            measured.metal_vs_cpu.0 < 1e-5,
            "T={tokens}: metal diverges from cpu, rel_l2 {:.3e}",
            measured.metal_vs_cpu.0
        );
        assert!(
            measured.reduce_reads_packed,
            "T={tokens}: the reduce must read the weight leaf with its packed format"
        );
        assert!(
            !measured.elementwise_over_leaf,
            "T={tokens}: no standalone elementwise may read the packed weight leaf"
        );
    }
}

#[test]
fn q4k_real_chain_at_prefill_token_counts_is_correct_or_refused_by_name() {
    let fixture = fixture();
    let mut tiled_cells = 0;
    for tokens in [64, 512] {
        match run_case_or_refusal(
            "q4k-real-chain-prefill",
            REAL,
            Weight::Q4K,
            tokens,
            &fixture,
        ) {
            Ok(measured) => {
                print_row("q4k-real-chain-prefill", tokens, &measured);
                if measured.form == Some(ContractionForm::Tiled) {
                    tiled_cells += 1;
                    assert!(
                        measured.metal_vs_ref[1] < 1e-5,
                        "T={tokens}: tiled metal diverges from the weight-tile-staged reference, rel_l2 {:.3e}",
                        measured.metal_vs_ref[1]
                    );
                    assert!(
                        measured.cpu_vs_ref < 1e-5,
                        "T={tokens}: cpu diverges from the unrounded reference, rel_l2 {:.3e}",
                        measured.cpu_vs_ref
                    );
                } else {
                    assert!(
                        measured.metal_vs_cpu.0 < 1e-5,
                        "T={tokens}: rowwise metal diverges from cpu, rel_l2 {:.3e}",
                        measured.metal_vs_cpu.0
                    );
                }
                assert!(
                    !measured.elementwise_over_leaf,
                    "T={tokens}: no standalone elementwise may read the packed weight leaf"
                );
            }
            Err((refusals, over_leaf)) => {
                eprintln!("REFUSED q4k-real-chain-prefill T={tokens} {refusals:?}");
                assert!(
                    refusals
                        .iter()
                        .all(|refusal| matches!(refusal, EmitError::PackedRowNotServed { .. })),
                    "T={tokens}: a reduce may only be refused as PackedRowNotServed, got {refusals:?}"
                );
                assert!(
                    !over_leaf,
                    "T={tokens}: no standalone elementwise may read the packed weight leaf"
                );
            }
        }
    }
    assert!(
        tiled_cells > 0,
        "no prefill cell lowered the packed product as Tiled, so the staged oracle never ran"
    );
}

#[test]
fn q4k_leaf_activation_sweep_prints_lowering_and_error_per_token_count() {
    let fixture = fixture();
    let variant = Variant {
        chain: false,
        ..REAL
    };
    for tokens in 1..=4 {
        let measured = run_case("q4k-leaf", variant, Weight::Q4K, tokens, &fixture);
        print_row("q4k-leaf", tokens, &measured);
    }
}

#[test]
fn toggle_a_weight_map_in_iteration_order_at_two_tokens() {
    let fixture = fixture();
    let variant = Variant {
        in_order: true,
        ..REAL
    };
    let measured = run_case("toggle-a-inorder", variant, Weight::Q4K, 2, &fixture);
    print_row("toggle-a-inorder", 2, &measured);
}

#[test]
fn toggle_b_unit_axis_dropped_at_two_tokens() {
    let fixture = fixture();
    let variant = Variant {
        unit: false,
        ..REAL
    };
    let measured = run_case("toggle-b-nounit", variant, Weight::Q4K, 2, &fixture);
    print_row("toggle-b-nounit", 2, &measured);
}

#[test]
fn toggle_c_dense_weight_at_two_tokens() {
    let fixture = fixture();
    let measured = run_case("toggle-c-dense", REAL, Weight::Dense, 2, &fixture);
    print_row("toggle-c-dense", 2, &measured);
}
