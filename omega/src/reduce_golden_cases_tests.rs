//! The reduce programs the per-backend reduce goldens (`src/{cuda,wgsl,msl}_reduce_golden/`) pin.
//! Every backend renders the same bound ops, so the text a shared `render::reduce` body must
//! reproduce is comparable across Metal, CUDA and WGSL. The dtype is a parameter each backend's
//! test reads from its own fixtures.

use alloc::vec;
use alloc::vec::Vec;

use proxima_numeric::{DType, NumericFormat, NumericPolicy};
use proxima_tensor::{
    AxisTerm, BoundOp, Extent, IndexMap, Keep, NodeId, Op, Reduce, ReduceInit, ScalarOp, append,
    bind, infer, map,
};

use crate::fixture_format::reading_packed;

pub(crate) const ROWS: u32 = 4;
pub(crate) const WIDE_FOLD: u32 = 4096;
const SUPER_BLOCK_ELEMENTS: u16 = 256;

fn bind_node(program: &[Op], node: NodeId) -> BoundOp {
    let shapes = infer(program, &[]).expect("infer succeeds");
    bind(program, &shapes, &[node], NumericPolicy::default())
        .expect("bind succeeds")
        .into_iter()
        .next()
        .expect("one bound op")
}

fn input(program: &mut Vec<Op>, dtype: DType, shape: &[u32]) -> NodeId {
    append(
        program,
        Op::Input {
            dtype,
            shape: shape.iter().map(|extent| Extent::Static(*extent)).collect(),
            name: None,
        },
    )
}

struct Fold<'a> {
    body: ScalarOp,
    keep: Keep,
    rank: u16,
    in_axes: &'a [u16],
    out_axes: &'a [u16],
}

fn reduce_node(program: &mut Vec<Op>, dtype: DType, operand: NodeId, fold: &Fold) -> NodeId {
    append(
        program,
        Op::Reduce(Reduce {
            dtype,
            body: fold.body,
            init: ReduceInit::Zero,
            operand,
            in_map: IndexMap::Affine(map::projection(fold.rank, fold.in_axes)),
            out_map: IndexMap::Affine(map::projection(fold.rank, fold.out_axes)),
            keep: fold.keep,
            name: None,
        }),
    )
}

fn sum_rows(rank: u16, in_axes: &'static [u16], out_axes: &'static [u16]) -> Fold<'static> {
    Fold {
        body: ScalarOp::Add,
        keep: Keep::Reduce,
        rank,
        in_axes,
        out_axes,
    }
}

/// `body` folded over the last axis of a dense `[rows, fold]` activation
pub(crate) fn last_axis_reduce(dtype: DType, rows: u32, fold: u32, body: ScalarOp) -> BoundOp {
    let mut program = Vec::new();
    let activation = input(&mut program, dtype, &[rows, fold]);
    let spec = Fold {
        body,
        ..sum_rows(2, &[0, 1], &[0])
    };
    let node = reduce_node(&mut program, dtype, activation, &spec);
    bind_node(&program, node)
}

/// a sum over the middle axis of `[batch, fold, width]`, so the fold strides across `width`
pub(crate) fn middle_axis_sum(dtype: DType, batch: u32, fold: u32, width: u32) -> BoundOp {
    let mut program = Vec::new();
    let activation = input(&mut program, dtype, &[batch, fold, width]);
    let node = reduce_node(
        &mut program,
        dtype,
        activation,
        &sum_rows(3, &[0, 1, 2], &[0, 2]),
    );
    bind_node(&program, node)
}

/// an inclusive prefix sum over a rank-1 activation
#[cfg(any(feature = "cuda", feature = "wgpu-backend"))]
pub(crate) fn prefix_scan(dtype: DType, extent: u32) -> BoundOp {
    let mut program = Vec::new();
    let activation = input(&mut program, dtype, &[extent]);
    let spec = Fold {
        keep: Keep::Scan,
        ..sum_rows(1, &[0], &[0])
    };
    let node = reduce_node(&mut program, dtype, activation, &spec);
    bind_node(&program, node)
}

/// a sum over a rank-1 activation into one output
pub(crate) fn single_output_sum(dtype: DType, fold: u32) -> BoundOp {
    let mut program = Vec::new();
    let activation = input(&mut program, dtype, &[fold]);
    let node = reduce_node(&mut program, dtype, activation, &sum_rows(1, &[0], &[]));
    bind_node(&program, node)
}

fn product_of(program: &mut Vec<Op>, dtype: DType, operands: Vec<(NodeId, IndexMap)>) -> NodeId {
    append(
        program,
        Op::Elementwise {
            dtype,
            body: ScalarOp::Multiply,
            operands,
            name: None,
        },
    )
}

/// `Reduce(Add)` over `Multiply(lhs[m, k], rhs[k, n])`, both operands dense
pub(crate) fn dense_product_reduce(dtype: DType, rows: u32, fold: u32, columns: u32) -> BoundOp {
    let mut program = Vec::new();
    let lhs = input(&mut program, dtype, &[rows, fold]);
    let rhs = input(&mut program, dtype, &[fold, columns]);
    let operands = vec![
        (lhs, IndexMap::Affine(map::projection(3, &[0, 2]))),
        (rhs, IndexMap::Affine(map::projection(3, &[2, 1]))),
    ];
    let product = product_of(&mut program, dtype, operands);
    let node = reduce_node(
        &mut program,
        dtype,
        product,
        &sum_rows(3, &[0, 1, 2], &[0, 1]),
    );
    bind_node(&program, node)
}

/// the first 256-element block format `formats` names
pub(crate) fn super_block_format(
    formats: impl Iterator<Item = NumericFormat>,
) -> Option<NumericFormat> {
    formats.into_iter().find(|format| {
        matches!(format, NumericFormat::Block(_))
            && format.packed_elements() == SUPER_BLOCK_ELEMENTS
    })
}

/// one token against a packed weight: `Reduce(Add)` over `Multiply(weight[rows, k], activation[k])`
pub(crate) fn packed_weight_product(
    dtype: DType,
    rows: u32,
    fold: u32,
    format: NumericFormat,
) -> BoundOp {
    let mut program = Vec::new();
    let weight = input(&mut program, dtype, &[rows, fold]);
    let activation = input(&mut program, dtype, &[fold]);
    let operands = vec![
        (weight, IndexMap::Affine(map::projection(2, &[0, 1]))),
        (activation, IndexMap::Affine(map::projection(2, &[1]))),
    ];
    let product = product_of(&mut program, dtype, operands);
    let node = reduce_node(&mut program, dtype, product, &sum_rows(2, &[0, 1], &[0]));
    reading_packed(bind_node(&program, node), weight, format)
}

/// a row sum whose consumer adds a per-row bias, which bind fuses into the reduce's epilogue
pub(crate) fn row_sum_with_bias_epilogue(dtype: DType, rows: u32, fold: u32) -> BoundOp {
    let mut program = Vec::new();
    let activation = input(&mut program, dtype, &[rows, fold]);
    let reduced = reduce_node(&mut program, dtype, activation, &sum_rows(2, &[0, 1], &[0]));
    let bias = input(&mut program, dtype, &[rows]);
    let consumer = append(
        &mut program,
        Op::Elementwise {
            dtype,
            body: ScalarOp::Add,
            operands: vec![
                (reduced, IndexMap::Affine(map::projection(1, &[0]))),
                (bias, IndexMap::Affine(map::projection(1, &[0]))),
            ],
            name: None,
        },
    );
    bind_node(&program, consumer)
}

/// `Σ_k table[ids[s], k]` over `(s, k)`: a gathered operand whose index does not vary with `k`
pub(crate) fn gathered_row_sum(dtype: DType, vocab: u32, width: u32, seq: u32) -> BoundOp {
    let mut program = Vec::new();
    let table = input(&mut program, dtype, &[vocab, width]);
    let ids = input(&mut program, dtype, &[seq]);
    let gathered = IndexMap::Computed {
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
    let gathered_read = append(
        &mut program,
        Op::Elementwise {
            dtype,
            body: ScalarOp::Identity,
            operands: vec![(table, gathered)],
            name: None,
        },
    );
    let node = reduce_node(
        &mut program,
        dtype,
        gathered_read,
        &sum_rows(2, &[0, 1], &[0]),
    );
    bind_node(&program, node)
}

/// writes `rendered` to `path` when `write_var` is set, otherwise asserts it equals the recording
pub(crate) fn assert_golden(write_var: &str, path: &str, name: &str, rendered: &str) {
    if std::env::var_os(write_var).is_some() {
        let directory = std::path::Path::new(path)
            .parent()
            .expect("a golden path has a directory");
        std::fs::create_dir_all(directory).expect("create the golden directory");
        std::fs::write(path, rendered).expect("write the golden");
        return;
    }
    let recorded = std::fs::read_to_string(path).expect("the recorded golden exists");
    assert_eq!(rendered, recorded, "{name} reduce text drifted");
}
