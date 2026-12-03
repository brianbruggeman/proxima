//! PROXNUM-820: one packed contraction, K spread over several reduce axes,
//! at several token rows, Metal against an independent reference and CPU.
//!
//! Real shape (MiniCPM-OCR `blk.0.ssm_out`, node 165 of the bound program):
//! `Reduce(Add)` over iteration axes 1,2,3 = `1 x 16 heads x 128` of
//! `Mul(activation, Mul(weight Q4_K [2048, 1024], const 1.0))`, the weight read
//! through `axis1 * 2048 + axis0 * 128 + axis2`. On the real model, 2 token rows
//! come out with `rel_l2 1.155` against CPU while 1 row matches.
//!
//! Two axes of variation isolate the trigger:
//! - the K spelling: the real rank-5 program, the same with the size-1 axis
//!   removed (rank 4), and the K axes flattened to one (rank 3);
//! - the activation: a plain `Input` leaf, or the real program's held
//!   elementwise chain (`ssm_out`'s activation is `Mul(Mul(a, b) read through
//!   permuted maps, c)`, not a leaf).
//!
//! Every cell compares Metal and CPU with a dequantize-then-dot reference
//! computed here, independent of both backends, so two backends agreeing on
//! one wrong answer cannot pass. Each prints its chosen form
//! (`contraction_form`, `packed_row_rows`, `packed_row_k_split`,
//! `activation_rows_per_fold`) and the worst absolute error of Metal and CPU
//! against the reference and of Metal against CPU.

#![cfg(all(feature = "cpu", feature = "metal", target_os = "macos"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use omega::backend::{Engine, GpuDriver, execute_plan_named, plan_named};
use omega::bind_plan::{BindConfig, bind_and_lower};
use omega::msl::executes_for;
use omega::{Codec, EmitKnobs};
use proxima_gguf::quant::q4_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
use proxima_numeric::compare::max_abs_diff;
use proxima_numeric::{DType, NumericFormat, NumericPolicy, PackedRows};
use proxima_tensor::bind::LeafFormats;
use proxima_tensor::test_support::Lcg;
use proxima_tensor::{
    AxisTerm, Extent, IndexMap, IndexPattern, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit,
    ScalarOp, affine, append, infer, projection,
};

const HEADS: u32 = 16;
const HEAD_DIM: u32 = 128;
const IN_DIM: u32 = HEADS * HEAD_DIM;
const OUT_DIM: u32 = 1024;

/// How the contraction's K axes are spelled in the program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Spelling {
    /// `[rows, 1, 16, 128]`, rank-5 iteration: the real `ssm_out` program.
    Real,
    /// `[rows, 16, 128]`, rank-4 iteration: the real program without the size-1 axis.
    SizeOneRemoved,
    /// `[rows, 2048]`, rank-3 iteration: one K axis.
    Flattened,
}

/// What produces the activation operand of the contraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Activation {
    /// One `Input` leaf.
    Leaf,
    /// `Mul(Mul(a, b), c)` over three leaves, held by the binder until the reduce.
    Chain,
    /// A chain whose first leaf is read flat (`[rows, 2048]`) through the two-term map `head * 128 + lane`, rank-5 spelling only.
    MultiTermChain,
}

/// Everything a cell needs: the program, its reduce, the leaf data after the
/// weight (program input order), and the activation those leaves compute.
struct Cell {
    program: Vec<Op>,
    sum: NodeId,
    leaves: Vec<PackedRows>,
    effective: PackedRows,
}

macro_rules! rows {
    ($values:expr) => {
        PackedRows::from_values(&NumericFormat::host_element(), &$values)
            .expect("the host element holds its own values")
    };
}

macro_rules! decoded {
    ($rows:expr) => {{
        let mut out = Vec::new();
        $rows.decode_all(&mut out).expect("host rows decode");
        out
    }};
}

fn host_dtype(format: &NumericFormat) -> DType {
    let NumericFormat::Scalar(layout) = format else {
        panic!("the host element is a scalar layout");
    };
    DType::Layout(*layout)
}

/// The format whose block is exactly what `quantize` writes: the elements and bytes of one
/// `quantize` block.
fn quantized_codec(elements: usize, bytes: usize) -> Codec {
    Codec::every()
        .find(|format| {
            usize::from(format.elements_per_block()) == elements
                && usize::from(format.bytes_per_block()) == bytes
        })
        .expect("a described format holds the quantizer's block")
}

fn random_rows(seed: u64, count: usize) -> PackedRows {
    let mut lcg = Lcg(seed);
    let values: Vec<_> = (0..count).map(|_| lcg.next_unit()).collect();
    rows!(values)
}

fn input(program: &mut Vec<Op>, dtype: DType, dims: &[u32]) -> NodeId {
    append(
        program,
        Op::Input {
            dtype,
            shape: dims.iter().copied().map(Extent::Static).collect(),
            name: Some(format!("input{}", program.len())),
        },
    )
}

fn input_names(program: &[Op]) -> Vec<String> {
    program
        .iter()
        .filter_map(|op| match op {
            Op::Input { name, .. } => name.clone(),
            _ => None,
        })
        .collect()
}

fn multiply(
    program: &mut Vec<Op>,
    dtype: DType,
    left: (NodeId, IndexPattern),
    right: (NodeId, IndexPattern),
) -> NodeId {
    append(
        program,
        Op::Elementwise {
            dtype,
            body: ScalarOp::Multiply,
            operands: vec![
                (left.0, IndexMap::Affine(left.1)),
                (right.0, IndexMap::Affine(right.1)),
            ],
            name: None,
        },
    )
}

fn reduce(program: &mut Vec<Op>, dtype: DType, operand: NodeId, rank: u16) -> NodeId {
    let all: Vec<u16> = (0..rank).collect();
    append(
        program,
        Op::Reduce(Reduce {
            dtype,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand,
            in_map: IndexMap::Affine(projection(rank, &all)),
            out_map: IndexMap::Affine(projection(rank, &[0, rank - 1])),
            keep: Keep::Reduce,
            name: None,
        }),
    )
}

/// The activation, built after the weight leaf. Returns its node, its natural
/// shape's rank, the leaf data it reads and the flat `[rows, K]` values it computes.
fn activation_node(
    program: &mut Vec<Op>,
    dtype: DType,
    rows: u32,
    spelling: Spelling,
    activation: Activation,
) -> (NodeId, Vec<PackedRows>, PackedRows) {
    let count = rows as usize * IN_DIM as usize;
    let natural: Vec<u32> = match spelling {
        Spelling::Real => vec![rows, 1, HEADS, HEAD_DIM],
        Spelling::SizeOneRemoved => vec![rows, HEADS, HEAD_DIM],
        Spelling::Flattened => vec![rows, IN_DIM],
    };
    if activation == Activation::Leaf {
        let node = input(program, dtype, &natural);
        let data = random_rows(97 + u64::from(rows), count);
        return (node, vec![data.clone()], data);
    }
    let scale_len = match spelling {
        Spelling::Real | Spelling::SizeOneRemoved => HEAD_DIM as usize,
        Spelling::Flattened => IN_DIM as usize,
    };
    let (first_data, scale_data, third_data) = (
        random_rows(11 + u64::from(rows), count),
        random_rows(13, scale_len),
        random_rows(17 + u64::from(rows), count),
    );
    let (first_values, scale, third_values) = (
        decoded!(first_data),
        decoded!(scale_data),
        decoded!(third_data),
    );
    let rank = natural.len() as u16;
    let identity: Vec<u16> = (0..rank).collect();
    if activation == Activation::MultiTermChain {
        let scale_data = random_rows(13, IN_DIM as usize);
        let scale = decoded!(scale_data);
        let first = input(program, dtype, &[rows, IN_DIM]);
        let scale_node = input(program, dtype, &[HEADS, HEAD_DIM]);
        let third = input(program, dtype, &natural);
        let scaled = multiply(
            program,
            dtype,
            (
                first,
                affine(
                    3,
                    &[
                        (&[AxisTerm::projection(0)], 0),
                        (
                            &[
                                AxisTerm::scaled(1, HEAD_DIM as i32),
                                AxisTerm::projection(2),
                            ],
                            0,
                        ),
                    ],
                ),
            ),
            (scale_node, projection(3, &[1, 2])),
        );
        let node = multiply(
            program,
            dtype,
            (scaled, projection(4, &[0, 2, 3])),
            (third, projection(4, &identity)),
        );
        let effective: Vec<_> = (0..count)
            .map(|at| (first_values[at] * scale[at % IN_DIM as usize]) * third_values[at])
            .collect();
        return (
            node,
            vec![first_data, scale_data, third_data],
            rows!(effective),
        );
    }
    let (node, effective) = match spelling {
        Spelling::Real => {
            let first = input(program, dtype, &[rows, HEAD_DIM, HEADS, 1]);
            let scale_node = input(program, dtype, &[HEAD_DIM]);
            let third = input(program, dtype, &[rows, HEADS, 1, HEAD_DIM]);
            let scaled = multiply(
                program,
                dtype,
                (first, projection(4, &identity)),
                (scale_node, projection(4, &[1])),
            );
            let node = multiply(
                program,
                dtype,
                (scaled, projection(4, &[0, 3, 2, 1])),
                (third, projection(4, &[0, 2, 1, 3])),
            );
            let (heads, dim, rows_n) = (HEADS as usize, HEAD_DIM as usize, rows as usize);
            let mut effective = vec![0.0; count];
            for token in 0..rows_n {
                for head in 0..heads {
                    for lane in 0..dim {
                        let from_first = first_values[(token * dim + lane) * heads + head];
                        let value = (from_first * scale[lane])
                            * third_values[(token * heads + head) * dim + lane];
                        effective[token * heads * dim + head * dim + lane] = value;
                    }
                }
            }
            (node, effective)
        }
        Spelling::SizeOneRemoved | Spelling::Flattened => {
            let first = input(program, dtype, &natural);
            let scale_node = input(program, dtype, &[scale_len as u32]);
            let third = input(program, dtype, &natural);
            let scaled = multiply(
                program,
                dtype,
                (first, projection(rank, &identity)),
                (scale_node, projection(rank, &[rank - 1])),
            );
            let node = multiply(
                program,
                dtype,
                (scaled, projection(rank, &identity)),
                (third, projection(rank, &identity)),
            );
            let effective: Vec<_> = (0..count)
                .map(|at| (first_values[at] * scale[at % scale_len]) * third_values[at])
                .collect();
            (node, effective)
        }
    };
    (
        node,
        vec![first_data, scale_data, third_data],
        rows!(effective),
    )
}

fn cell(dtype: DType, rows: u32, spelling: Spelling, activation: Activation) -> Cell {
    let mut program = Vec::new();
    input(&mut program, dtype, &[IN_DIM, OUT_DIM]);
    let weight = NodeId(0);
    let (activation_node, leaves, effective) =
        activation_node(&mut program, dtype, rows, spelling, activation);
    let ones = append(
        &mut program,
        Op::Constant {
            dtype,
            shape: match spelling {
                Spelling::Real => vec![
                    Extent::Static(HEADS),
                    Extent::Static(1),
                    Extent::Static(HEAD_DIM),
                ],
                Spelling::SizeOneRemoved => vec![Extent::Static(HEADS), Extent::Static(HEAD_DIM)],
                Spelling::Flattened => vec![Extent::Static(IN_DIM)],
            },
            value: 1.0,
        },
    );
    let (weight_map, ones_map, activation_map, weight_in_product, rank) = match spelling {
        Spelling::Real => (
            affine(
                4,
                &[
                    (
                        &[
                            AxisTerm::scaled(1, IN_DIM as i32),
                            AxisTerm::scaled(0, HEAD_DIM as i32),
                            AxisTerm::projection(2),
                        ],
                        0,
                    ),
                    (&[AxisTerm::projection(3)], 0),
                ],
            ),
            projection(4, &[0, 1, 2]),
            projection(5, &[0, 1, 2, 3]),
            projection(5, &[2, 1, 3, 4]),
            5,
        ),
        Spelling::SizeOneRemoved => (
            affine(
                3,
                &[
                    (
                        &[
                            AxisTerm::scaled(0, HEAD_DIM as i32),
                            AxisTerm::projection(1),
                        ],
                        0,
                    ),
                    (&[AxisTerm::projection(2)], 0),
                ],
            ),
            projection(3, &[0, 1]),
            projection(4, &[0, 1, 2]),
            projection(4, &[1, 2, 3]),
            4,
        ),
        Spelling::Flattened => (
            projection(2, &[0, 1]),
            projection(2, &[0]),
            projection(3, &[0, 1]),
            projection(3, &[1, 2]),
            3,
        ),
    };
    let scaled_weight = multiply(&mut program, dtype, (weight, weight_map), (ones, ones_map));
    let product = multiply(
        &mut program,
        dtype,
        (activation_node, activation_map),
        (scaled_weight, weight_in_product),
    );
    let sum = reduce(&mut program, dtype, product, rank);
    Cell {
        program,
        sum,
        leaves,
        effective,
    }
}

/// `OUT_DIM` rows of `IN_DIM` elements in GGUF's `[out, in]` row-major Q4_K layout.
fn pack_rows(rows: &[PackedRows]) -> Vec<u8> {
    let row_bytes = IN_DIM as usize / QK_K * BLOCK_BYTES;
    let mut packed = vec![0u8; rows.len() * row_bytes];
    for (row, out) in rows.iter().zip(packed.chunks_exact_mut(row_bytes)) {
        quantize(&decoded!(row), out).expect("in_dim is a whole multiple of QK_K");
    }
    packed
}

/// `expected[token * OUT_DIM + out]`: dequantize each weight row, dot it with each activation row.
fn reference(packed: &[u8], activation: &PackedRows) -> PackedRows {
    let row_bytes = IN_DIM as usize / QK_K * BLOCK_BYTES;
    let mut weights = Vec::new();
    for row_packed in packed.chunks_exact(row_bytes) {
        let mut row = vec![0.0; IN_DIM as usize];
        dequantize(row_packed, &mut row).expect("packed row dequantizes");
        weights.push(row);
    }
    let activation = decoded!(activation);
    let mut expected = Vec::new();
    for token in activation.as_chunks::<{ IN_DIM as usize }>().0 {
        for row in &weights {
            let dot = row
                .iter()
                .zip(token)
                .fold(libm::fabs(0.0), |sum, (weight, value)| {
                    libm::fma((*weight).into(), (*value).into(), sum)
                });
            expected.push(dot as _);
        }
    }
    rows!(expected)
}

/// The worst absolute difference; a NaN anywhere makes it unbounded.
fn worst_abs(left: &PackedRows, right: &PackedRows) -> PackedRows {
    max_abs_diff(left, right).unwrap_or_else(|_| rows!([1.0 / 0.0]))
}

/// The chosen form, read off the op `bind_and_lower` (the stage `omega::plan` runs) produced.
fn chosen_form(cell: &Cell, blocks: &[QuantizedBlock<'_>]) -> String {
    let formats = LeafFormats::from_blocks(&cell.program, blocks);
    let shapes = infer(&cell.program, &[]).expect("the program infers");
    let facts = executes_for(&EmitKnobs::from_env());
    let config = BindConfig::new(NumericPolicy::default(), true, &formats);
    let bound = bind_and_lower(&cell.program, &shapes, &[cell.sum], &config, &facts)
        .expect("binds and lowers");
    let op = bound
        .resolved
        .iter()
        .find(|op| op.node == cell.sum)
        .expect("the reduce is bound");
    let kernel = omega::emit(op, NumericPolicy::default()).expect("the op emits");
    format!(
        "contraction_form={:?} packed_row_rows={:?} packed_row_k_split={:?} activation_rows_per_fold={:?} entry={} tiled_mma={} grid_threads={} bound_ops={}",
        op.contraction_form,
        op.packed_row_rows,
        op.packed_row_k_split,
        op.activation_rows_per_fold,
        kernel.entry,
        kernel.source.contains("simdgroup_multiply_accumulate"),
        kernel.grid.threads,
        bound.resolved.len(),
    )
}

fn run_cell(spelling: Spelling, activation: Activation, rows: u32) {
    let weight_rows: Vec<PackedRows> = (0..OUT_DIM)
        .map(|row| random_rows(7_000 + u64::from(row), IN_DIM as usize))
        .collect();
    let packed = pack_rows(&weight_rows);
    let dtype = host_dtype(&NumericFormat::host_element());
    let cell = cell(dtype, rows, spelling, activation);
    let expected = reference(&packed, &cell.effective);
    let leaves: Vec<Vec<_>> = cell.leaves.iter().map(|leaf| decoded!(leaf)).collect();
    let mut blocks = vec![QuantizedBlock::Packed {
        codec: quantized_codec(QK_K, BLOCK_BYTES),
        bytes: &packed,
    }];
    blocks.extend(
        leaves
            .iter()
            .map(|leaf| QuantizedBlock::from(leaf.as_slice())),
    );
    let form = chosen_form(&cell, &blocks);

    let names = input_names(&cell.program);
    let named: Vec<(&str, QuantizedBlock<'_>)> = names
        .iter()
        .map(String::as_str)
        .zip(blocks.iter().copied())
        .collect();
    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &cell.program,
        &[],
        &named,
        &[cell.sum],
        NumericPolicy::bit_exact(),
    )
    .expect("cpu plans the contraction");
    let cpu = execute_plan_named(&mut cpu_plan, &named).expect("cpu runs the contraction");
    let mut metal_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Metal),
        &cell.program,
        &[],
        &named,
        &[cell.sum],
        NumericPolicy::default(),
    )
    .expect("metal plans the contraction");
    let metal = execute_plan_named(&mut metal_plan, &named).expect("metal runs the contraction");

    let (cpu_root, metal_root) = (cpu.root(), metal.root());
    let count = rows as usize * OUT_DIM as usize;
    let label = format!("{spelling:?}/{activation:?} rows={rows}");
    assert_eq!(cpu_root.len(), count, "{label}: cpu produced no output");
    assert_eq!(metal_root.len(), count, "{label}: metal produced no output");
    let (cpu_rows, metal_rows) = (rows!(cpu_root), rows!(metal_root));
    let cpu_error = decoded!(worst_abs(&cpu_rows, &expected))[0];
    let metal_error = decoded!(worst_abs(&metal_rows, &expected))[0];
    let metal_vs_cpu = decoded!(worst_abs(&metal_rows, &cpu_rows))[0];
    eprintln!(
        "CELL {label} | {form} | max_abs_err metal_vs_reference={metal_error:e} cpu_vs_reference={cpu_error:e} metal_vs_cpu={metal_vs_cpu:e}"
    );
    let peak = decoded!(expected)
        .iter()
        .fold(libm::fabsf(0.0), |peak, value| peak.max(value.abs()));
    assert!(
        cpu_error <= 0.02 * peak,
        "{label}: cpu disagrees with the dequantize+dot reference (max_abs_err={cpu_error}, peak={peak}); the reference is not trustworthy"
    );
    assert!(
        metal_error <= 0.02 * peak,
        "{label}: metal disagrees with the dequantize+dot reference (max_abs_err={metal_error}, peak={peak}, metal_vs_cpu={metal_vs_cpu}) form: {form}"
    );
}

macro_rules! cells {
    ($($name:ident: $spelling:expr, $activation:expr, $rows:expr;)*) => {
        $(
            #[test]
            fn $name() {
                run_cell($spelling, $activation, $rows);
            }
        )*
    };
}

cells! {
    real_rank5_leaf_activation_matches_reference_at_1_row: Spelling::Real, Activation::Leaf, 1;
    real_rank5_leaf_activation_matches_reference_at_2_rows: Spelling::Real, Activation::Leaf, 2;
    real_rank5_leaf_activation_matches_reference_at_3_rows: Spelling::Real, Activation::Leaf, 3;
    real_rank5_leaf_activation_matches_reference_at_8_rows: Spelling::Real, Activation::Leaf, 8;
    real_rank5_chain_activation_matches_reference_at_1_row: Spelling::Real, Activation::Chain, 1;
    real_rank5_chain_activation_matches_reference_at_2_rows: Spelling::Real, Activation::Chain, 2;
    real_rank5_chain_activation_matches_reference_at_3_rows: Spelling::Real, Activation::Chain, 3;
    real_rank5_chain_activation_matches_reference_at_8_rows: Spelling::Real, Activation::Chain, 8;
    size_one_axis_removed_leaf_activation_matches_reference_at_1_row: Spelling::SizeOneRemoved, Activation::Leaf, 1;
    size_one_axis_removed_leaf_activation_matches_reference_at_2_rows: Spelling::SizeOneRemoved, Activation::Leaf, 2;
    size_one_axis_removed_leaf_activation_matches_reference_at_3_rows: Spelling::SizeOneRemoved, Activation::Leaf, 3;
    size_one_axis_removed_leaf_activation_matches_reference_at_8_rows: Spelling::SizeOneRemoved, Activation::Leaf, 8;
    size_one_axis_removed_chain_activation_matches_reference_at_1_row: Spelling::SizeOneRemoved, Activation::Chain, 1;
    size_one_axis_removed_chain_activation_matches_reference_at_2_rows: Spelling::SizeOneRemoved, Activation::Chain, 2;
    size_one_axis_removed_chain_activation_matches_reference_at_3_rows: Spelling::SizeOneRemoved, Activation::Chain, 3;
    size_one_axis_removed_chain_activation_matches_reference_at_8_rows: Spelling::SizeOneRemoved, Activation::Chain, 8;
    flattened_leaf_activation_matches_reference_at_1_row: Spelling::Flattened, Activation::Leaf, 1;
    flattened_leaf_activation_matches_reference_at_2_rows: Spelling::Flattened, Activation::Leaf, 2;
    flattened_leaf_activation_matches_reference_at_3_rows: Spelling::Flattened, Activation::Leaf, 3;
    flattened_leaf_activation_matches_reference_at_8_rows: Spelling::Flattened, Activation::Leaf, 8;
    flattened_chain_activation_matches_reference_at_1_row: Spelling::Flattened, Activation::Chain, 1;
    flattened_chain_activation_matches_reference_at_2_rows: Spelling::Flattened, Activation::Chain, 2;
    flattened_chain_activation_matches_reference_at_3_rows: Spelling::Flattened, Activation::Chain, 3;
    flattened_chain_activation_matches_reference_at_8_rows: Spelling::Flattened, Activation::Chain, 8;
}

cells! {
    real_rank5_multi_term_chain_activation_matches_reference_at_1_row: Spelling::Real, Activation::MultiTermChain, 1;
    real_rank5_multi_term_chain_activation_matches_reference_at_2_rows: Spelling::Real, Activation::MultiTermChain, 2;
    real_rank5_multi_term_chain_activation_matches_reference_at_3_rows: Spelling::Real, Activation::MultiTermChain, 3;
    real_rank5_multi_term_chain_activation_matches_reference_at_8_rows: Spelling::Real, Activation::MultiTermChain, 8;
}
