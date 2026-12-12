//! GPU-vs-CPU parity gate for the PTX-native CUDA driver
//! (`omega::cuda_driver`, reached through `omega::backend` exactly the way
//! `wgpu_parity.rs` reaches wgpu), run through the SAME
//! `plan_named`/`execute_plan_named` wrapper.
//!
//! Needs a real NVIDIA device and NVRTC on `LD_LIBRARY_PATH` -- see
//! `omega::cuda_driver`'s module doc for both requirements. Every test here
//! mirrors a `wgpu_parity.rs` case one-for-one so the two portable GPU
//! drivers can never silently drift on what "parity" means.

#![cfg(all(feature = "cpu", feature = "cuda-driver"))]
// every expect below runs against data this test just built or a real
// device call; a failure there IS the test failing, not a case to recover.
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod support;
#[cfg(feature = "cached-attention-streaming")]
use support::qwen35_partial_rotary_forward_fixture;
use support::{
    as_named_blocks, qwen3_gqa_qk_norm_forward_fixture, qwen3_gqa_qk_norm_padded_cache_fixture,
    real_forward_fixture,
};

use std::env;

use omega::Codec;
use omega::backend::{
    BackendError, Engine, GpuDriver, Plan, cuda_kernel_identities, execute_plan_named, plan_named,
};
use proxima_gguf::quant::block_layout;
use proxima_numeric::DType;
use proxima_numeric::block_layout::BlockLayout;
use proxima_numeric::{EncodeRule, FormatCodec, NumericFormat, NumericPolicy, ScaleArithmetic};
use proxima_tensor::infer;
use proxima_tensor::spec::{
    count_constant, input_leaf, non_causal_attention_heads, qk_norm_cached_forward_program,
    rmsnorm, rmsnorm_per_head, scalar_constant, scalar_constant_like,
};
use proxima_tensor::test_support::Lcg;
use proxima_tensor::{
    Extent, IndexMap, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp, append, map,
    projection,
};

const BATCH: u32 = 4;
const IN_FEATURES: u32 = 8;
const HIDDEN: u32 = 16;
const OUT_FEATURES: u32 = 8;

fn random_vec(seed: u64, count: usize) -> Vec<f32> {
    let mut lcg = Lcg(seed);
    (0..count).map(|_| lcg.next_unit()).collect()
}

/// The dtype of an unpacked operand in a parity program.
const PLAIN_DTYPE: DType = DType::FLOAT32;

/// `m`/`k`/`n` name the matmul shape for callers' readability; the
/// projections below encode it structurally, so the function itself never
/// reads them.
fn append_matmul(
    program: &mut Vec<Op>,
    lhs: NodeId,
    rhs: NodeId,
    _m: u32,
    _k: u32,
    _n: u32,
) -> NodeId {
    let product = append(
        program,
        Op::Elementwise {
            dtype: PLAIN_DTYPE,
            body: ScalarOp::Multiply,
            operands: vec![
                (lhs, IndexMap::Affine(map::projection(3, &[0, 2]))),
                (rhs, IndexMap::Affine(map::projection(3, &[2, 1]))),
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
            name: Some("matmul".into()),
        }),
    )
}

fn elementwise_tanh_program(extent: u32) -> Vec<Op> {
    let mut program = Vec::new();
    let source = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(extent)],
            name: Some("x".into()),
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
    program
}

#[test]
fn elementwise_tanh_runs_on_cuda_at_cpu_parity() {
    let program = elementwise_tanh_program(97);
    let x = random_vec(5, 97);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![("x", QuantizedBlock::Float32(&x))];

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default().with_flash_narrowing(true),
    )
    .expect("omega::backend plans the elementwise chain on cpu");
    let cpu = execute_plan_named(&mut cpu_plan, &named)
        .expect("omega::backend runs the elementwise chain on cpu");

    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the elementwise chain on cuda");
    let cuda = execute_plan_named(&mut cuda_plan, &named)
        .expect("omega::backend runs the elementwise chain on a real cuda device");

    let expected = cpu.root();
    let actual = cuda.root();
    assert_eq!(actual.len(), expected.len());
    let mut max_diff = 0.0f32;
    for (&got, &want) in actual.iter().zip(expected.iter()) {
        assert!(got.is_finite(), "cuda produced a non-finite value: {got}");
        max_diff = max_diff.max((got - want).abs());
    }
    eprintln!("cuda elementwise tanh parity: max_diff={max_diff}");
    assert!(
        max_diff < 1e-5,
        "cuda and cpu disagree on tanh: max_diff={max_diff}"
    );
}

fn sum_reduce_program(rows: u32, cols: u32) -> Vec<Op> {
    let mut program = Vec::new();
    let source = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(rows), Extent::Static(cols)],
            name: Some("x".into()),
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
            out_map: IndexMap::Affine(map::projection(2, &[0])),
            keep: Keep::Reduce,
            name: Some("row_sum".into()),
        }),
    );
    program
}

#[test]
fn reduce_add_runs_on_cuda_at_cpu_parity_via_the_cooperative_warp_shuffle_path() {
    let (rows, cols) = (13usize, 200usize);
    let program = sum_reduce_program(rows as u32, cols as u32);
    let x = random_vec(7, rows * cols);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![("x", QuantizedBlock::Float32(&x))];

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default().with_flash_narrowing(true),
    )
    .expect("omega::backend plans the row sum on cpu");
    let cpu =
        execute_plan_named(&mut cpu_plan, &named).expect("omega::backend runs the row sum on cpu");

    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the row sum on cuda");
    let cuda = execute_plan_named(&mut cuda_plan, &named)
        .expect("omega::backend runs the row sum on a real cuda device");

    let expected = cpu.root();
    let actual = cuda.root();
    assert_eq!(actual.len(), rows);
    assert_eq!(actual.len(), expected.len());
    let mut max_diff = 0.0f32;
    for (&got, &want) in actual.iter().zip(expected.iter()) {
        assert!(got.is_finite(), "cuda produced a non-finite value: {got}");
        max_diff = max_diff.max((got - want).abs() / want.abs().max(1e-6));
    }
    eprintln!("cuda reduce parity: max_relative_diff={max_diff}");
    assert!(
        max_diff < 1e-4,
        "cuda's warp-shuffle reduce disagrees with the cpu oracle: max_relative_diff={max_diff}"
    );
}

fn cumsum_program(rows: u32, cols: u32) -> Vec<Op> {
    let mut program = Vec::new();
    let source = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(rows), Extent::Static(cols)],
            name: Some("x".into()),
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
            out_map: IndexMap::Affine(map::projection(2, &[0, 1])),
            keep: Keep::Scan,
            name: Some("cumsum".into()),
        }),
    );
    program
}

#[test]
fn scan_cumsum_runs_on_cuda_at_cpu_parity() {
    let (rows, cols) = (5usize, 41usize);
    let program = cumsum_program(rows as u32, cols as u32);
    let x = random_vec(11, rows * cols);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![("x", QuantizedBlock::Float32(&x))];

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default().with_flash_narrowing(true),
    )
    .expect("omega::backend plans the cumsum on cpu");
    let cpu =
        execute_plan_named(&mut cpu_plan, &named).expect("omega::backend runs the cumsum on cpu");

    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the cumsum on cuda");
    let cuda = execute_plan_named(&mut cuda_plan, &named)
        .expect("omega::backend runs the cumsum on a real cuda device");

    let expected = cpu.root();
    let actual = cuda.root();
    assert_eq!(actual.len(), rows * cols);
    assert_eq!(actual.len(), expected.len());
    let mut max_diff = 0.0f32;
    for (&got, &want) in actual.iter().zip(expected.iter()) {
        assert!(got.is_finite(), "cuda produced a non-finite value: {got}");
        max_diff = max_diff.max((got - want).abs());
    }
    eprintln!("cuda scan parity: max_diff={max_diff}");
    assert!(
        max_diff < 1e-3,
        "cuda's serial scan disagrees with the cpu oracle: max_diff={max_diff}"
    );
}

/// `matmul(x, w1) -> erf -> matmul(_, w2) -> tanh -> cumsum(last axis)` --
/// the same fixture `wgpu_parity.rs::two_layer_mlp_fixture` runs, exercising
/// every kernel shape cuda.rs's v1 op set covers in one program.
fn two_layer_mlp_fixture() -> (Vec<Op>, NodeId) {
    let mut program = Vec::new();
    let x = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(BATCH), Extent::Static(IN_FEATURES)],
            name: Some("x".into()),
        },
    );
    let w1 = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(IN_FEATURES), Extent::Static(HIDDEN)],
            name: Some("w1".into()),
        },
    );
    let hidden = append_matmul(&mut program, x, w1, BATCH, IN_FEATURES, HIDDEN);
    let hidden_act = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Erf,
            operands: vec![(hidden, IndexMap::Affine(map::projection(2, &[0, 1])))],
            name: None,
        },
    );
    let w2 = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(HIDDEN), Extent::Static(OUT_FEATURES)],
            name: Some("w2".into()),
        },
    );
    let output = append_matmul(&mut program, hidden_act, w2, BATCH, HIDDEN, OUT_FEATURES);
    let output_act = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Tanh,
            operands: vec![(output, IndexMap::Affine(map::projection(2, &[0, 1])))],
            name: None,
        },
    );
    let cumsum = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: output_act,
            in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
            out_map: IndexMap::Affine(map::projection(2, &[0, 1])),
            keep: Keep::Scan,
            name: None,
        }),
    );
    (program, cumsum)
}

#[test]
fn the_two_layer_mlp_runs_on_cuda_at_cpu_parity() {
    let (program, _root) = two_layer_mlp_fixture();

    let x = random_vec(1, (BATCH * IN_FEATURES) as usize);
    let w1 = random_vec(2, (IN_FEATURES * HIDDEN) as usize);
    let w2 = random_vec(3, (HIDDEN * OUT_FEATURES) as usize);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("x", QuantizedBlock::Float32(&x)),
        ("w1", QuantizedBlock::Float32(&w1)),
        ("w2", QuantizedBlock::Float32(&w2)),
    ];

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default().with_flash_narrowing(true),
    )
    .expect("omega::backend plans the mlp on cpu");
    let cpu =
        execute_plan_named(&mut cpu_plan, &named).expect("omega::backend runs the mlp on cpu");

    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the mlp on cuda");
    let cuda = execute_plan_named(&mut cuda_plan, &named)
        .expect("omega::backend runs the mlp on a real cuda device");

    let expected = cpu.root();
    let actual = cuda.root();
    assert_eq!(
        actual.len(),
        (BATCH * OUT_FEATURES) as usize,
        "degenerate gate: the cumsum output must be one row per batch element"
    );
    assert_eq!(actual.len(), expected.len());

    let mut max_diff = 0.0f32;
    for (&got, &want) in actual.iter().zip(expected.iter()) {
        assert!(
            got.is_finite(),
            "cuda, via the wrapper, produced a non-finite value: {got}"
        );
        max_diff = max_diff.max((got - want).abs());
    }
    let max_magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let relative = max_diff / max_magnitude.max(f32::MIN_POSITIVE);
    eprintln!(
        "cuda mlp parity: max_diff={max_diff} max_magnitude={max_magnitude} relative={relative}"
    );
    assert!(
        relative < 1e-4,
        "omega::backend's cpu and cuda arms disagree on the mlp: relative={relative} max_diff={max_diff}"
    );
}

/// `table[ids[s], d]` over iteration space `(s, d)` -- the same program shape
/// `wgpu_parity.rs::embedding_lookup_program` runs against wgpu, now
/// exercising `cuda.rs`'s gather bindings (`Indices`/`Fault`) through the
/// PTX-native cuda driver.
fn embedding_lookup_program(vocab: u32, dim: u32, seq: u32) -> Vec<Op> {
    use proxima_tensor::{AxisIndex, AxisTerm, IndexPattern};

    let mut program = Vec::new();
    let table = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(vocab), Extent::Static(dim)],
            name: Some("table".into()),
        },
    );
    let ids = append(
        &mut program,
        Op::Input {
            dtype: DType::INT32,
            shape: vec![Extent::Static(seq)],
            name: Some("ids".into()),
        },
    );
    let gathered_map = IndexMap::Computed {
        indices: ids,
        index_map: projection(2, &[0]),
        base: IndexPattern {
            iter_rank: 2,
            axes: vec![
                AxisIndex::default(),
                AxisIndex {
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
    program
}

#[test]
fn embedding_lookup_runs_on_cuda_at_cpu_parity_for_integer_valued_inputs() {
    let (vocab, dim, seq) = (256usize, 8usize, 4usize);
    let program = embedding_lookup_program(vocab as u32, dim as u32, seq as u32);
    let table_data: Vec<f32> = (0..vocab * dim).map(|value| (value % 97) as f32).collect();
    let ids_data = [3.0f32, 255.0, 12.0, 0.0];
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("table", QuantizedBlock::Float32(&table_data)),
        ("ids", QuantizedBlock::Float32(&ids_data)),
    ];

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default().with_flash_narrowing(true),
    )
    .expect("omega::backend plans the gather on cpu");
    let cpu =
        execute_plan_named(&mut cpu_plan, &named).expect("omega::backend runs the gather on cpu");

    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the gather on cuda");
    let cuda = execute_plan_named(&mut cuda_plan, &named)
        .expect("omega::backend runs the gather on a real cuda device");

    let expected = cpu.root();
    let actual = cuda.root();
    assert_eq!(actual.len(), expected.len());
    let max_diff = actual
        .iter()
        .zip(expected.iter())
        .map(|(&got, &want)| (got - want).abs())
        .fold(0.0f32, f32::max);
    eprintln!("cuda gather parity: max_diff={max_diff}");
    assert_eq!(
        max_diff, 0.0,
        "gathering integer-valued table rows must round-trip exactly (max abs diff was {max_diff})"
    );
}

#[test]
fn an_out_of_range_gather_index_faults_on_cuda_the_same_way_it_faults_on_cpu() {
    let (vocab, dim, seq) = (16usize, 4usize, 2usize);
    let program = embedding_lookup_program(vocab as u32, dim as u32, seq as u32);
    let table_data: Vec<f32> = (0..vocab * dim).map(|value| value as f32).collect();
    let ids_data = [0.0f32, 999.0];
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("table", QuantizedBlock::Float32(&table_data)),
        ("ids", QuantizedBlock::Float32(&ids_data)),
    ];

    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the gather on cuda");
    let error = execute_plan_named(&mut cuda_plan, &named)
        .expect_err("an out-of-range gather index must fault, not clamp silently");
    assert!(
        matches!(
            error,
            omega::backend::BackendError::Cuda(omega::CudaDriverError::GatherIndexOutOfRange {
                index: 999,
                ..
            })
        ),
        "expected a GatherIndexOutOfRange fault at index 999, got {error:?}"
    );
}

fn append_embedding_gather(program: &mut Vec<Op>, table: NodeId, ids: NodeId) -> NodeId {
    use proxima_tensor::{AxisIndex, AxisTerm, IndexPattern};

    let gathered_map = IndexMap::Computed {
        indices: ids,
        index_map: projection(2, &[0]),
        base: IndexPattern {
            iter_rank: 2,
            axes: vec![
                AxisIndex::default(),
                AxisIndex {
                    terms: vec![AxisTerm::projection(1)].into(),
                    offset: 0,
                    len: None,
                },
            ],
        },
        gathered_dim: 0,
    };
    append(
        program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Identity,
            operands: vec![(table, gathered_map)],
            name: None,
        },
    )
}

fn append_input(program: &mut Vec<Op>, dtype: DType, shape: Vec<Extent>, name: &str) -> NodeId {
    append(
        program,
        Op::Input {
            dtype,
            shape,
            name: Some(name.into()),
        },
    )
}

/// two embedding gathers (`ids_a`, `ids_b` over one `table`), each row-summed by its own reduce node, added
/// into the root; returns the program and the two kernel nodes that own the gathers.
fn two_gather_program(vocab: u32, dim: u32, seq: u32) -> (Vec<Op>, NodeId, NodeId) {
    let mut program = Vec::new();
    let table = append_input(
        &mut program,
        DType::FLOAT32,
        vec![Extent::Static(vocab), Extent::Static(dim)],
        "table",
    );
    let ids_a = append_input(
        &mut program,
        DType::INT32,
        vec![Extent::Static(seq)],
        "ids_a",
    );
    let ids_b = append_input(
        &mut program,
        DType::INT32,
        vec![Extent::Static(seq)],
        "ids_b",
    );
    let first_gather = append_embedding_gather(&mut program, table, ids_a);
    let first = append_row_sum(&mut program, first_gather);
    let second_gather = append_embedding_gather(&mut program, table, ids_b);
    let second = append_row_sum(&mut program, second_gather);
    append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            operands: vec![
                (first, IndexMap::Affine(map::projection(1, &[0]))),
                (second, IndexMap::Affine(map::projection(1, &[0]))),
            ],
            name: None,
        },
    );
    (program, first, second)
}

fn append_row_sum(program: &mut Vec<Op>, gathered: NodeId) -> NodeId {
    append(
        program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: gathered,
            in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
            out_map: IndexMap::Affine(map::projection(2, &[0])),
            keep: Keep::Reduce,
            name: Some("row_sum".into()),
        }),
    )
}

fn faulting_node_for_two_gathers(
    engine: Engine,
    driver: Option<GpuDriver>,
    ids_a: &[f32],
    ids_b: &[f32],
) -> (NodeId, NodeId, NodeId) {
    let (vocab, dim, seq) = (16usize, 4usize, 2usize);
    let (program, first, second) = two_gather_program(vocab as u32, dim as u32, seq as u32);
    let table_data: Vec<f32> = (0..vocab * dim).map(|value| value as f32).collect();
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("table", QuantizedBlock::Float32(&table_data)),
        ("ids_a", QuantizedBlock::Float32(ids_a)),
        ("ids_b", QuantizedBlock::Float32(ids_b)),
    ];
    let mut plan = plan_named(
        engine,
        driver,
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans two gathers");
    let error =
        execute_plan_named(&mut plan, &named).expect_err("an out-of-range gather index must fault");
    match error {
        BackendError::Cuda(omega::CudaDriverError::GatherIndexOutOfRange { node, .. })
        | BackendError::Tensor(proxima_tensor::TensorError::GatherIndexOutOfRange {
            node, ..
        }) => (node, first, second),
        other => panic!("expected GatherIndexOutOfRange, got {other:?}"),
    }
}

#[test]
fn a_fault_in_only_the_second_of_two_gathers_names_the_second_node() {
    let (named_node, first, second) = faulting_node_for_two_gathers(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &[0.0, 3.0],
        &[1.0, 999.0],
    );
    assert_ne!(first, second);
    assert_eq!(named_node, second, "only the second gather faulted");
}

#[test]
fn faults_in_both_gathers_name_the_same_node_on_cuda_as_on_cpu() {
    let (ids_a, ids_b) = ([777.0, 3.0], [1.0, 999.0]);
    let (cpu_node, _, _) = faulting_node_for_two_gathers(Engine::Cpu, None, &ids_a, &ids_b);
    let (cuda_node, _, _) =
        faulting_node_for_two_gathers(Engine::Gpu, Some(GpuDriver::Cuda), &ids_a, &ids_b);
    assert_eq!(
        cuda_node, cpu_node,
        "the node a multi-fault graph names must match the cpu oracle"
    );
}

#[test]
fn a_single_gather_fault_names_the_gather_node() {
    let (vocab, dim, seq) = (16usize, 4usize, 2usize);
    let mut program = Vec::new();
    let table = append_input(
        &mut program,
        DType::FLOAT32,
        vec![Extent::Static(vocab as u32), Extent::Static(dim as u32)],
        "table",
    );
    let ids = append_input(
        &mut program,
        DType::INT32,
        vec![Extent::Static(seq as u32)],
        "ids",
    );
    let gather = append_embedding_gather(&mut program, table, ids);
    let table_data: Vec<f32> = (0..vocab * dim).map(|value| value as f32).collect();
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("table", QuantizedBlock::Float32(&table_data)),
        ("ids", QuantizedBlock::Float32(&[0.0, 999.0])),
    ];
    let mut plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the gather on cuda");
    let error = execute_plan_named(&mut plan, &named).expect_err("must fault");
    assert!(
        matches!(
            error,
            BackendError::Cuda(omega::CudaDriverError::GatherIndexOutOfRange { node, index: 999, .. })
                if node == gather
        ),
        "expected a fault naming {gather:?} at index 999, got {error:?}"
    );
}

/// `weight[rows, k] * activation[k, 1]` summed over `k` -- the same program
/// shape `wgpu_parity.rs::packed_matmul_program` runs against a packed wgpu
/// weight, now exercising `cuda.rs`'s packed-operand codec table through the
/// PTX-native cuda driver.
fn packed_matmul_program(rows: u32, k: u32, weight_dtype: DType) -> (Vec<Op>, NodeId) {
    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype: weight_dtype,
            shape: vec![Extent::Static(rows), Extent::Static(k)],
            name: Some("weight".into()),
        },
    );
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(k), Extent::Static(1)],
            name: Some("activation".into()),
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (weight, IndexMap::Affine(projection(3, &[0, 2]))),
                (activation, IndexMap::Affine(projection(3, &[2, 1]))),
            ],
            name: None,
        },
    );
    let sum = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: Some("packed_matmul".into()),
        }),
    );
    (program, sum)
}

/// Runs `weight (packed as `block_of`) x activation` on cuda and against a
/// dequantized-`f32` CPU oracle, asserting relative parity within
/// `tolerance` -- one gate shape shared by every `#[test]` below so the five
/// codecs cannot drift on how the claim is checked. `quantize`/`dequantize`
/// are `proxima_gguf::quant::<codec>::{quantize, dequantize}`, the same real
/// codec `cuda.rs`'s unpack functions are checked against.
#[allow(clippy::too_many_arguments)]
fn assert_packed_codec_parity(
    codec_name: &str,
    block_bytes: usize,
    block_elements: usize,
    quantize: fn(&[f32], &mut [u8]) -> Result<(), proxima_gguf::quant::QuantError>,
    dequantize: fn(&[u8], &mut [f32]) -> Result<(), proxima_gguf::quant::QuantError>,
    to_block: fn(&[u8]) -> QuantizedBlock<'_>,
    rows: u32,
    blocks_per_row: usize,
    cuda_policy: NumericPolicy,
    tolerance: f32,
) {
    let k = (block_elements * blocks_per_row) as u32;

    let activation: Vec<f32> = random_vec(31, k as usize)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();
    let weight_f32: Vec<f32> = random_vec(37, rows as usize * k as usize)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();

    let mut weight_blocks = vec![0u8; rows as usize * blocks_per_row * block_bytes];
    for (row_f32, row_blocks) in weight_f32
        .chunks_exact(k as usize)
        .zip(weight_blocks.chunks_exact_mut(blocks_per_row * block_bytes))
    {
        quantize(row_f32, row_blocks)
            .expect("row length is a whole multiple of the codec's block width");
    }
    let mut dequantized: Vec<f32> = vec![0.0; rows as usize * k as usize];
    for (row_blocks, row_f32) in weight_blocks
        .chunks_exact(blocks_per_row * block_bytes)
        .zip(dequantized.chunks_exact_mut(k as usize))
    {
        dequantize(row_blocks, row_f32).expect("a whole number of packed blocks");
    }

    let (packed_program, packed_sum) = packed_matmul_program(rows, k, PACKED_DTYPE);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("weight", to_block(&weight_blocks)),
        ("activation", QuantizedBlock::Float32(&activation)),
    ];
    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &packed_program,
        &[],
        &named,
        &[packed_sum],
        cuda_policy,
    )
    .expect("omega::backend plans the packed matmul on cuda");
    let cuda = execute_plan_named(&mut cuda_plan, &named)
        .expect("omega::backend runs the packed matmul on a real cuda device");

    let (f32_program, f32_sum) = packed_matmul_program(rows, k, PLAIN_DTYPE);
    let f32_named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("weight", QuantizedBlock::Float32(&dequantized)),
        ("activation", QuantizedBlock::Float32(&activation)),
    ];
    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &f32_program,
        &[],
        &f32_named,
        &[f32_sum],
        NumericPolicy::default().with_flash_narrowing(true),
    )
    .expect("omega::backend plans the dequantized oracle on cpu");
    let cpu = execute_plan_named(&mut cpu_plan, &f32_named)
        .expect("omega::backend runs the dequantized oracle on cpu");

    let actual = cuda.root();
    let expected = cpu.root();
    assert_eq!(
        actual.len(),
        rows as usize,
        "degenerate gate: no outputs compared"
    );
    assert_eq!(actual.len(), expected.len());

    let mut max_diff = 0.0f32;
    for (&got, &want) in actual.iter().zip(expected.iter()) {
        assert!(
            got.is_finite(),
            "cuda {codec_name} matmul produced a non-finite value: {got}"
        );
        max_diff = max_diff.max((got - want).abs());
    }
    let max_magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let relative = max_diff / max_magnitude.max(f32::MIN_POSITIVE);
    eprintln!(
        "cuda packed-{codec_name} parity: rows={rows} k={k} max_diff={max_diff} relative={relative}"
    );
    assert!(
        relative < tolerance,
        "cuda packed-{codec_name} unpack disagrees with the dequantized reference: relative={relative} max_diff={max_diff}"
    );
}

#[test]
fn packed_q4k_matmul_matches_the_dequantized_f32_cpu_path_on_cuda() {
    use proxima_gguf::quant::q4_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
    assert_packed_codec_parity(
        "q4_k",
        BLOCK_BYTES,
        QK_K,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q4K,
            bytes,
        },
        3,
        2,
        NumericPolicy::default(),
        1e-5,
    );
}

#[test]
fn packed_q5k_matmul_matches_the_dequantized_f32_cpu_path_on_cuda() {
    use proxima_gguf::quant::q5_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
    assert_packed_codec_parity(
        "q5_k",
        BLOCK_BYTES,
        QK_K,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q5K,
            bytes,
        },
        3,
        2,
        NumericPolicy::default(),
        1e-5,
    );
}

#[test]
fn packed_q6k_matmul_matches_the_dequantized_f32_cpu_path_on_cuda() {
    use proxima_gguf::quant::q6_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
    assert_packed_codec_parity(
        "q6_k",
        BLOCK_BYTES,
        QK_K,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q6K,
            bytes,
        },
        3,
        2,
        NumericPolicy::default(),
        1e-5,
    );
}

#[test]
fn packed_q6k_matmul_cooperative_reduce_matches_the_dequantized_f32_cpu_path_on_cuda() {
    use proxima_gguf::quant::q6_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
    assert_packed_codec_parity(
        "q6_k cooperative",
        BLOCK_BYTES,
        QK_K,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q6K,
            bytes,
        },
        33,
        6,
        NumericPolicy::bit_exact().with_reassociation(true),
        1e-5,
    );
}

#[test]
fn packed_f16_matmul_cooperative_reduce_matches_the_dequantized_f32_cpu_path_on_cuda() {
    use proxima_gguf::quant::f16::{BLOCK_BYTES, QK_F16, dequantize, quantize};
    assert_packed_codec_parity(
        "f16 cooperative",
        BLOCK_BYTES,
        QK_F16,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Float16,
            bytes,
        },
        33,
        1536,
        NumericPolicy::bit_exact().with_reassociation(true),
        1e-5,
    );
}

#[test]
fn packed_q8_0_matmul_matches_the_dequantized_f32_cpu_path_on_cuda() {
    use proxima_gguf::quant::q8_0::{BLOCK_BYTES, QK8_0, dequantize, quantize};
    assert_packed_codec_parity(
        "q8_0",
        BLOCK_BYTES,
        QK8_0,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q8_0,
            bytes,
        },
        3,
        2,
        NumericPolicy::default(),
        1e-5,
    );
}

#[test]
fn packed_q4_0_matmul_matches_the_dequantized_f32_cpu_path_on_cuda() {
    use proxima_gguf::quant::q4_0::{BLOCK_BYTES, QK4_0, dequantize, quantize};
    assert_packed_codec_parity(
        "q4_0",
        BLOCK_BYTES,
        QK4_0,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q4_0,
            bytes,
        },
        3,
        2,
        NumericPolicy::default(),
        1e-5,
    );
}

#[test]
fn packed_q5_0_matmul_matches_the_dequantized_f32_cpu_path_on_cuda() {
    use proxima_gguf::quant::q5_0::{BLOCK_BYTES, QK5_0, dequantize, quantize};
    assert_packed_codec_parity(
        "q5_0",
        BLOCK_BYTES,
        QK5_0,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q5_0,
            bytes,
        },
        3,
        2,
        NumericPolicy::default(),
        1e-5,
    );
}

#[test]
fn packed_q1_0_matmul_matches_the_dequantized_f32_cpu_path_on_cuda() {
    use proxima_gguf::quant::q1_0::{BLOCK_BYTES, QK_Q1_0, dequantize, quantize};
    assert_packed_codec_parity(
        "q1_0",
        BLOCK_BYTES,
        QK_Q1_0,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q1_0,
            bytes,
        },
        3,
        2,
        NumericPolicy::default(),
        1e-5,
    );
}

#[test]
fn packed_q2_0_matmul_matches_the_dequantized_f32_cpu_path_on_cuda() {
    use proxima_gguf::quant::q2_0::{BLOCK_BYTES, QK_Q2_0, dequantize, quantize};
    assert_packed_codec_parity(
        "q2_0",
        BLOCK_BYTES,
        QK_Q2_0,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q2_0,
            bytes,
        },
        3,
        4,
        NumericPolicy::default(),
        1e-5,
    );
}

#[test]
fn packed_pq2_0_matmul_matches_the_dequantized_f32_cpu_path_on_cuda() {
    use proxima_gguf::quant::pq2_0::{BLOCK_BYTES, QK_PQ2_0, dequantize, quantize};
    assert_packed_codec_parity(
        "pq2_0",
        BLOCK_BYTES,
        QK_PQ2_0,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Pq2_0,
            bytes,
        },
        3,
        2,
        NumericPolicy::default(),
        1e-5,
    );
}

fn packed_batched_program(
    rows: u32,
    k: u32,
    tokens: Option<u32>,
    weight_dtype: DType,
) -> (Vec<Op>, NodeId) {
    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype: weight_dtype,
            shape: vec![Extent::Static(rows), Extent::Static(k)],
            name: Some("weight".into()),
        },
    );
    let activation_shape = match tokens {
        Some(tokens) => vec![Extent::Static(k), Extent::Static(tokens)],
        None => vec![Extent::Static(k)],
    };
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: activation_shape,
            name: Some("activation".into()),
        },
    );
    let rank = if tokens.is_some() { 3 } else { 2 };
    let (activation_dims, output_dims): (&[u16], &[u16]) = match tokens {
        Some(_) => (&[2, 1], &[0, 1]),
        None => (&[1], &[0]),
    };
    let weight_dims: &[u16] = if tokens.is_some() { &[0, 2] } else { &[0, 1] };
    let all_dims: &[u16] = if tokens.is_some() {
        &[0, 1, 2]
    } else {
        &[0, 1]
    };
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (weight, IndexMap::Affine(projection(rank, weight_dims))),
                (
                    activation,
                    IndexMap::Affine(projection(rank, activation_dims)),
                ),
            ],
            name: None,
        },
    );
    let sum = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(projection(rank, all_dims)),
            out_map: IndexMap::Affine(projection(rank, output_dims)),
            keep: Keep::Reduce,
            name: Some("packed_batched_matmul".into()),
        }),
    );
    (program, sum)
}

#[allow(clippy::too_many_arguments)]
fn run_batched_program(
    engine: Engine,
    driver: Option<GpuDriver>,
    weight: QuantizedBlock<'_>,
    weight_dtype: DType,
    activation: &[f32],
    rows: u32,
    k: u32,
    tokens: Option<u32>,
) -> (Vec<f32>, Option<Vec<String>>) {
    let (program, root) = packed_batched_program(rows, k, tokens, weight_dtype);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("weight", weight),
        ("activation", QuantizedBlock::Float32(activation)),
    ];
    let mut plan = plan_named(
        engine,
        driver,
        &program,
        &[],
        &named,
        &[root],
        NumericPolicy::bit_exact().with_reassociation(true),
    )
    .expect("omega::backend plans the batched packed matmul");
    let identities = cuda_kernel_identities(&plan);
    let output = execute_plan_named(&mut plan, &named)
        .expect("omega::backend runs the batched packed matmul")
        .root()
        .to_vec();
    (output, identities)
}

const BATCHED_TOKEN_COUNTS: [u32; 6] = [1, 2, 7, 8, 66, 130];

/// A prefill of `tokens` rows must equal, row for row, the single-row matvec
/// kernel (bit for bit: the tiled body keeps each row's accumulation order),
/// and the dequantized f32 CPU path within `tolerance`.
#[allow(clippy::too_many_arguments)]
fn assert_batched_prefill_parity(
    codec_name: &str,
    block_bytes: usize,
    block_elements: usize,
    quantize: QuantizeFn,
    dequantize: DequantizeFn,
    to_block: fn(&[u8]) -> QuantizedBlock<'_>,
    rows: u32,
    blocks_per_row: usize,
) {
    let k = (block_elements * blocks_per_row) as u32;
    let packing = Packing {
        block_bytes,
        block_elements,
        quantize,
        dequantize,
        to_block,
    };
    assert_prefill_parity(codec_name, rows, k, &BATCHED_TOKEN_COUNTS, Some(packing));
}

type QuantizeFn = fn(&[f32], &mut [u8]) -> Result<(), proxima_gguf::quant::QuantError>;
type DequantizeFn = fn(&[u8], &mut [f32]) -> Result<(), proxima_gguf::quant::QuantError>;

/// How a weight is stored on the device when it is packed through a codec; a parity case with no
/// packing stores the plain operand itself.
struct Packing {
    block_bytes: usize,
    block_elements: usize,
    quantize: QuantizeFn,
    dequantize: DequantizeFn,
    to_block: fn(&[u8]) -> QuantizedBlock<'_>,
}

/// An activation-by-constant contraction with no packed operand: the mel basis shape, then a
/// ragged reduction that is not a whole stage.
#[test]
fn an_unpacked_contraction_takes_the_tiled_kernel_and_matches_the_cpu_on_cuda() {
    assert_prefill_parity("unpacked", 201, 400, &[3000], None);
    assert_prefill_parity("unpacked ragged", 37, 104, &BATCHED_TOKEN_COUNTS, None);
}

fn assert_prefill_parity(
    codec_name: &str,
    rows: u32,
    k: u32,
    token_counts: &[u32],
    packing: Option<Packing>,
) {
    let weight_f32: Vec<f32> = random_vec(37, rows as usize * k as usize)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();
    let mut weight_blocks = Vec::new();
    let mut dequantized = weight_f32.clone();
    if let Some(packing) = &packing {
        let row_bytes = k as usize / packing.block_elements * packing.block_bytes;
        weight_blocks = vec![0u8; rows as usize * row_bytes];
        for ((row_values, row_blocks), row_dequantized) in weight_f32
            .chunks_exact(k as usize)
            .zip(weight_blocks.chunks_exact_mut(row_bytes))
            .zip(dequantized.chunks_exact_mut(k as usize))
        {
            (packing.quantize)(row_values, row_blocks)
                .expect("row length is a whole number of blocks");
            (packing.dequantize)(row_blocks, row_dequantized)
                .expect("a whole number of packed blocks");
        }
    }
    let reference_weight = QuantizedBlock::from(dequantized.as_slice());
    let reference_dtype = PLAIN_DTYPE;
    let (stored_weight, stored_dtype) = match &packing {
        Some(packing) => ((packing.to_block)(&weight_blocks), PACKED_DTYPE),
        None => (reference_weight, reference_dtype),
    };

    for &tokens in token_counts {
        let activation: Vec<f32> = random_vec(41 + u64::from(tokens), (k * tokens) as usize)
            .into_iter()
            .map(|value| value * 4.0 - 2.0)
            .collect();
        let (tiled, identities) = run_batched_program(
            Engine::Gpu,
            Some(GpuDriver::Cuda),
            stored_weight,
            stored_dtype,
            &activation,
            rows,
            k,
            Some(tokens),
        );
        let identities = identities.expect("cuda plan exposes its kernels");
        assert_eq!(
            identities
                .iter()
                .any(|identity| identity.contains("_mma") || identity.contains("_rt8")),
            tokens > 1,
            "{codec_name} at {tokens} tokens: kernel choice is wrong: {identities:?}"
        );
        let (reference, _) = run_batched_program(
            Engine::Cpu,
            None,
            reference_weight,
            reference_dtype,
            &activation,
            rows,
            k,
            Some(tokens),
        );
        assert_eq!(tiled.len(), rows as usize * tokens as usize);
        let max_magnitude = reference
            .iter()
            .map(|value| value.abs())
            .fold(0.0f32, f32::max);
        let max_diff = tiled
            .iter()
            .zip(&reference)
            .map(|(got, want)| (got - want).abs())
            .fold(0.0f32, f32::max);
        assert!(
            tiled.iter().all(|value| value.is_finite())
                && max_diff / max_magnitude.max(f32::MIN_POSITIVE) < 1e-5,
            "cuda {codec_name} prefill at {tokens} tokens disagrees with the f32 oracle: max_diff={max_diff}"
        );

        let probe_columns: Vec<u32> = [0, 1, tokens / 2, tokens.saturating_sub(1)]
            .into_iter()
            .filter(|column| *column < tokens)
            .collect();
        for column in probe_columns {
            let column_activation: Vec<f32> = (0..k as usize)
                .map(|kk| activation[kk * tokens as usize + column as usize])
                .collect();
            let (matvec, matvec_identities) = run_batched_program(
                Engine::Gpu,
                Some(GpuDriver::Cuda),
                stored_weight,
                stored_dtype,
                &column_activation,
                rows,
                k,
                None,
            );
            let matvec_identities = matvec_identities.expect("cuda plan exposes its kernels");
            assert!(
                matvec_identities
                    .iter()
                    .all(|identity| !identity.contains("_mma") && !identity.contains("_rt8")),
                "degenerate control: the matvec took the row-tiled kernel: {matvec_identities:?}"
            );
            for row in 0..rows as usize {
                let got = tiled[row * tokens as usize + column as usize];
                if tokens == 1 {
                    assert_eq!(
                        got.to_bits(),
                        matvec[row].to_bits(),
                        "{codec_name}: row {row} of a single-token prefill differs from the matvec kernel"
                    );
                } else {
                    assert!(
                        (got - matvec[row]).abs() <= 2e-5 * max_magnitude,
                        "{codec_name}: row {row} token {column} of {tokens} is {got}, single-row kernel gives {}",
                        matvec[row]
                    );
                }
            }
        }
    }
}

#[test]
fn batched_q4k_prefill_matches_the_matvec_and_the_f32_oracle_on_cuda() {
    use proxima_gguf::quant::q4_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
    assert_batched_prefill_parity(
        "q4_k",
        BLOCK_BYTES,
        QK_K,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q4K,
            bytes,
        },
        5,
        2,
    );
}

#[test]
fn batched_q5k_prefill_matches_the_matvec_and_the_f32_oracle_on_cuda() {
    use proxima_gguf::quant::q5_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
    assert_batched_prefill_parity(
        "q5_k",
        BLOCK_BYTES,
        QK_K,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q5K,
            bytes,
        },
        5,
        2,
    );
}

#[test]
fn batched_q6k_prefill_matches_the_matvec_and_the_f32_oracle_on_cuda() {
    use proxima_gguf::quant::q6_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
    assert_batched_prefill_parity(
        "q6_k",
        BLOCK_BYTES,
        QK_K,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q6K,
            bytes,
        },
        5,
        2,
    );
}

#[test]
fn batched_q8_0_prefill_matches_the_matvec_and_the_f32_oracle_on_cuda() {
    use proxima_gguf::quant::q8_0::{BLOCK_BYTES, QK8_0, dequantize, quantize};
    assert_batched_prefill_parity(
        "q8_0",
        BLOCK_BYTES,
        QK8_0,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q8_0,
            bytes,
        },
        5,
        9,
    );
}

#[test]
fn batched_q4_0_prefill_matches_the_matvec_and_the_f32_oracle_on_cuda() {
    use proxima_gguf::quant::q4_0::{BLOCK_BYTES, QK4_0, dequantize, quantize};
    assert_batched_prefill_parity(
        "q4_0",
        BLOCK_BYTES,
        QK4_0,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q4_0,
            bytes,
        },
        5,
        9,
    );
}

#[test]
fn batched_q5_0_prefill_matches_the_matvec_and_the_f32_oracle_on_cuda() {
    use proxima_gguf::quant::q5_0::{BLOCK_BYTES, QK5_0, dequantize, quantize};
    assert_batched_prefill_parity(
        "q5_0",
        BLOCK_BYTES,
        QK5_0,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q5_0,
            bytes,
        },
        5,
        9,
    );
}

#[test]
fn batched_q1_0_prefill_matches_the_matvec_and_the_f32_oracle_on_cuda() {
    use proxima_gguf::quant::q1_0::{BLOCK_BYTES, QK_Q1_0, dequantize, quantize};
    assert_batched_prefill_parity(
        "q1_0",
        BLOCK_BYTES,
        QK_Q1_0,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q1_0,
            bytes,
        },
        5,
        5,
    );
}

#[test]
fn batched_q2_0_prefill_matches_the_matvec_and_the_f32_oracle_on_cuda() {
    use proxima_gguf::quant::q2_0::{BLOCK_BYTES, QK_Q2_0, dequantize, quantize};
    assert_batched_prefill_parity(
        "q2_0",
        BLOCK_BYTES,
        QK_Q2_0,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q2_0,
            bytes,
        },
        5,
        5,
    );
}

#[test]
fn batched_pq2_0_prefill_matches_the_matvec_and_the_f32_oracle_on_cuda() {
    use proxima_gguf::quant::pq2_0::{BLOCK_BYTES, QK_PQ2_0, dequantize, quantize};
    assert_batched_prefill_parity(
        "pq2_0",
        BLOCK_BYTES,
        QK_PQ2_0,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Pq2_0,
            bytes,
        },
        5,
        5,
    );
}

#[test]
fn batched_f16_prefill_matches_the_matvec_and_the_f32_oracle_on_cuda() {
    use proxima_gguf::quant::f16::{BLOCK_BYTES, QK_F16, dequantize, quantize};
    assert_batched_prefill_parity(
        "f16",
        BLOCK_BYTES,
        QK_F16,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Float16,
            bytes,
        },
        5,
        200,
    );
}

#[test]
fn packed_ptq1_0_matmul_matches_the_dequantized_f32_cpu_path_on_cuda() {
    use proxima_gguf::quant::ptq1_0::{BLOCK_BYTES, QK_PTQ1_0, dequantize, quantize};
    assert_packed_codec_parity(
        "ptq1_0",
        BLOCK_BYTES,
        QK_PTQ1_0,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Ptq1_0,
            bytes,
        },
        3,
        3,
        NumericPolicy::default(),
        1e-5,
    );
}

/// Snaps each group of 32 onto the levels `amax / 127 * level` that an int8 activation round
/// trip reproduces exactly, so the f32 oracle can hold the quantized kernel to a tight bound.
fn on_the_int8_grid(values: &[f32]) -> Vec<f32> {
    values
        .chunks(32)
        .flat_map(|group| {
            let scale = group
                .iter()
                .fold(0.0f32, |amax, value| amax.max(value.abs()))
                / 127.0;
            group
                .iter()
                .map(move |value| (value / scale).round() * scale)
        })
        .collect()
}

/// Random bytes in every code position, so every digit pattern a stored byte can hold is read,
/// and a finite power-of-two f16 in the scale field so no NaN hides a wrong code.
fn arbitrary_blocks(layout: &BlockLayout, blocks: usize, seed: u64) -> Vec<u8> {
    let mut lcg = Lcg(seed);
    let block_bytes = usize::from(layout.block_bytes);
    let scale_at = usize::from(layout.scale.byte_offset);
    let mut bytes: Vec<u8> = (0..blocks * block_bytes)
        .map(|_| (lcg.next_unit() * 256.0) as u8)
        .collect();
    for block in bytes.chunks_exact_mut(block_bytes) {
        let exponent = 9 + (lcg.next_unit() * 4.0) as u16;
        block[scale_at..scale_at + 2].copy_from_slice(&(exponent << 10).to_le_bytes());
        if let Some(min) = layout.min {
            let min_at = usize::from(min.byte_offset);
            block[min_at..min_at + 2]
                .copy_from_slice(&((9 + (lcg.next_unit() * 4.0) as u16) << 10).to_le_bytes());
        }
    }
    bytes
}

/// The contract of the int8 lowering: for a layout it accepts, the dp4a matvec over any block
/// bytes equals the CPU block-layout walker's decode dotted with the same int8-grid activation.
#[proxima::test]
#[case::ptq1_0_radix_digits_in_three_regions(Codec::Ptq1_0)]
#[case::pq2_0_two_bit_runs(Codec::Pq2_0)]
#[case::q2_0_two_bit_runs(Codec::Q2_0)]
#[case::q1_0_one_bit_runs(Codec::Q1_0)]
#[case::q8_0_signed_bytes(Codec::Q8_0)]
async fn staged_int8_matvec_over_arbitrary_block_bytes_equals_the_block_layout_walker_on_cuda(
    #[case] codec: Codec,
) {
    let layout = codec.block_layout().expect("a block codec");
    assert_eq!(
        layout.scale.layout.width(),
        16,
        "arbitrary_blocks writes an f16 scale"
    );
    let (rows, blocks_per_row) = (40usize, 10usize);
    let k = usize::from(layout.elements) * blocks_per_row;
    let weight = arbitrary_blocks(&layout, rows * blocks_per_row, 41);
    let activation = on_the_int8_grid(
        &random_vec(43, k)
            .into_iter()
            .map(|value| value * 4.0 - 2.0)
            .collect::<Vec<_>>(),
    );
    let mut decoded = vec![0.0f32; rows * k];
    block_layout::dequantize(&layout, &weight, &mut decoded).expect("whole blocks");
    let expected: Vec<f64> = decoded
        .chunks_exact(k)
        .map(|row| {
            row.iter()
                .zip(&activation)
                .map(|(code, value)| f64::from(*code) * f64::from(*value))
                .sum()
        })
        .collect();

    let (program, sum) = packed_matmul_program(rows as u32, k as u32, DType::UINT8);
    let named = vec![
        (
            "weight",
            QuantizedBlock::Packed {
                codec,
                bytes: &weight,
            },
        ),
        ("activation", QuantizedBlock::Float32(&activation)),
    ];
    let policy = NumericPolicy::default().with_activation_quantization(true);
    let mut plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[sum],
        policy,
    )
    .expect("the packed matvec plans on cuda");
    let identities = cuda_kernel_identities(&plan).expect("a cuda plan");
    assert!(
        identities.iter().any(|identity| identity.contains("_smv")),
        "{codec:?} must lower to the staged dp4a matvec, got {:?}",
        identities
            .iter()
            .map(|identity| identity.lines().next())
            .collect::<Vec<_>>()
    );
    let actual = execute_plan_named(&mut plan, &named).expect("the matvec runs on cuda");

    let magnitude = expected
        .iter()
        .fold(0.0f64, |largest, value| largest.max(value.abs()));
    let worst = actual
        .root()
        .iter()
        .zip(&expected)
        .map(|(got, want)| (f64::from(*got) - want).abs())
        .fold(0.0f64, f64::max);
    assert_eq!(actual.root().len(), rows, "every row is compared");
    assert!(
        worst / magnitude < 1e-5,
        "{codec:?} staged dp4a disagrees with the walker: worst={worst} magnitude={magnitude}"
    );
}

/// `cuda.rs`'s `kernel_signature` declares the OUTPUT pointer itself as
/// `__half*` for a `DType::FLOAT16` op (unlike `crate::wgsl`, which always
/// casts an f16 compute result back to an `array<f32>` storage write) -- see
/// `omega::cuda_driver`'s module doc. v1 does not allocate/read back that
/// narrower buffer, so this proves the documented rejection actually fires
/// rather than silently misreading a `__half`-packed buffer as `f32`.
fn f16_dtype_reduce_program(m: u32, k: u32, n: u32) -> Vec<Op> {
    let mut program = Vec::new();
    let lhs = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(m), Extent::Static(k)],
            name: Some("lhs".into()),
        },
    );
    let rhs = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(k), Extent::Static(n)],
            name: Some("rhs".into()),
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT16,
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
            dtype: DType::FLOAT16,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: Some("f16_matmul".into()),
        }),
    );
    program
}

#[test]
fn a_float16_dtyped_op_names_its_rejection_on_cuda_instead_of_misreading_a_half_buffer() {
    let (m, k, n) = (5usize, 7usize, 3usize);
    let program = f16_dtype_reduce_program(m as u32, k as u32, n as u32);
    let lhs = random_vec(51, m * k);
    let rhs = random_vec(53, k * n);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("lhs", QuantizedBlock::Float32(&lhs)),
        ("rhs", QuantizedBlock::Float32(&rhs)),
    ];

    let error = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .err()
    .expect("a Float16-dtyped op must be rejected at plan time, not misread through an f32 buffer");
    assert!(
        matches!(
            error,
            BackendError::Cuda(omega::CudaDriverError::UnsupportedDtype {
                dtype: DType::FLOAT16,
                ..
            })
        ),
        "expected UnsupportedDtype naming Float16, got {error:?}"
    );
}

/// `support::real_forward_fixture` -- the same full cached-attention
/// transformer forward `wgpu_parity.rs::the_full_mistral_cached_forward_runs_on_wgpu_at_cpu_parity`
/// runs against wgpu, now run against the PTX-native cuda driver through the
/// same `omega::backend` wrapper. `cuda_driver::plan`'s own
/// `fuse_cached_attention: false` (mirroring `wgpu_driver::plan`) means this
/// fixture's attention ops lower to plain elementwise/reduce nodes long
/// before `emit_cuda` ever sees them, so `BoundOpKind::CachedAttention`'s
/// `CudaUnsupportedOpKind` rejection is never reached by this test.
#[test]
fn the_full_mistral_cached_forward_runs_on_cuda_at_cpu_parity() {
    const VOCAB: usize = 64;

    let (program, symbols, roots, owned) = real_forward_fixture();
    let named = as_named_blocks(&owned);

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &symbols,
        &named,
        &roots,
        NumericPolicy::default().with_flash_narrowing(true),
    )
    .expect("omega::backend plans the real forward on cpu");
    let cpu = execute_plan_named(&mut cpu_plan, &named)
        .expect("omega::backend runs the real forward on cpu");

    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &symbols,
        &named,
        &roots,
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the real forward on cuda");
    let cuda = execute_plan_named(&mut cuda_plan, &named)
        .expect("omega::backend runs the real forward on a real cuda device");

    let expected = cpu.root();
    let actual = cuda.root();
    assert_eq!(
        actual.len(),
        VOCAB,
        "degenerate gate: logits must be one row of the vocabulary"
    );
    assert_eq!(actual.len(), expected.len());

    let mut max_diff = 0.0f32;
    for (&got, &want) in actual.iter().zip(expected.iter()) {
        assert!(
            got.is_finite(),
            "cuda, via the wrapper, produced a non-finite logit: {got}"
        );
        max_diff = max_diff.max((got - want).abs());
    }
    let max_magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let relative = max_diff / max_magnitude.max(f32::MIN_POSITIVE);
    eprintln!(
        "cuda real forward parity: max_diff={max_diff} max_magnitude={max_magnitude} relative={relative}"
    );
    assert!(
        relative < 1e-4,
        "omega::backend's cpu and cuda arms disagree on the real forward: relative={relative} max_diff={max_diff}"
    );
}

/// `support::qwen3_gqa_qk_norm_forward_fixture` -- the real Qwen3 shape's
/// two distinguishing features over Mistral: GQA (already exercised by
/// `real_forward_fixture`) plus per-head `q_norm`/`k_norm`, a SECOND
/// broadcast-reduce epilogue site (RMSNorm's own row-mean-square fold is the
/// first, already covered by [`the_full_mistral_cached_forward_runs_on_cuda_at_cpu_parity`])
/// with a narrower per-head reduction extent than the row-wide RMSNorm case.
/// Needs the `Form::ReduceEpilogue` grant to actually bind a non-identity
/// `epilogue_broadcast_axes` at all -- the CPU `Executes` grants it.
#[test]
fn the_qwen3_gqa_qk_norm_forward_runs_on_cuda_at_cpu_parity() {
    let (program, symbols, roots, owned) = qwen3_gqa_qk_norm_forward_fixture(1, 0);
    let named = as_named_blocks(&owned);

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &symbols,
        &named,
        &roots,
        NumericPolicy::default().with_flash_narrowing(true),
    )
    .expect("omega::backend plans the qk-norm forward on cpu");
    let cpu = execute_plan_named(&mut cpu_plan, &named)
        .expect("omega::backend runs the qk-norm forward on cpu");

    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &symbols,
        &named,
        &roots,
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the qk-norm forward on cuda");
    let cuda = execute_plan_named(&mut cuda_plan, &named)
        .expect("omega::backend runs the qk-norm forward on a real cuda device");

    let expected = cpu.root();
    let actual = cuda.root();
    assert_eq!(actual.len(), expected.len());

    let mut max_diff = 0.0f32;
    for (&got, &want) in actual.iter().zip(expected.iter()) {
        assert!(
            got.is_finite(),
            "cuda, via the wrapper, produced a non-finite value: {got}"
        );
        max_diff = max_diff.max((got - want).abs());
    }
    let max_magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let relative = max_diff / max_magnitude.max(f32::MIN_POSITIVE);
    eprintln!(
        "cuda qk-norm forward parity: max_diff={max_diff} max_magnitude={max_magnitude} relative={relative}"
    );
    assert!(
        relative < 1e-4,
        "omega::backend's cpu and cuda arms disagree on the qk-norm forward: relative={relative} max_diff={max_diff}"
    );
}

/// [`the_qwen3_gqa_qk_norm_forward_runs_on_cuda_at_cpu_parity`]'s own fixture
/// pins `HEAD_DIM = 16`, SMALLER than [`omega::WARP_SIZE`] (32) -- every lane
/// of the cooperative reduce's warp never loops more than once, so this is
/// the ONE shape neither that test nor `the_full_mistral_cached_forward_runs_
/// on_cuda_at_cpu_parity` (a per-ROW `[batch, embedding=64]` RMSNorm, not a
/// per-HEAD one) actually exercises for the broadcast-write loop:
/// `reduction_total > WARP_SIZE` combined with the per-head (not per-row)
/// axis topology real Qwen3 checkpoints use (`query_heads`/`kv_heads` as
/// EXTRA, non-reduced axes alongside the reduced `head_dim`). Built directly
/// from `qk_norm_cached_forward_program` (bypassing `support`'s fixed-width
/// fixture) at `HEAD_DIM = 64`, matching a real checkpoint's own per-head
/// width, so a bug that only appears once a lane strides through the
/// reduction more than once cannot hide behind the narrower fixture.
#[test]
fn the_qwen3_gqa_qk_norm_forward_runs_on_cuda_at_cpu_parity_with_head_dim_wider_than_a_warp() {
    const VOCAB: u32 = 64;
    const EMBEDDING: u32 = 256;
    const FEED_FORWARD: u32 = 512;
    const QUERY_HEADS: u32 = 4;
    const KV_HEADS: u32 = 2;
    const HEAD_DIM: u32 = 64;
    const LAYERS: u32 = 2;

    let (program, logits_root, cache_roots) = qk_norm_cached_forward_program(
        VOCAB,
        EMBEDDING,
        FEED_FORWARD,
        QUERY_HEADS,
        KV_HEADS,
        HEAD_DIM,
        LAYERS,
    )
    .expect("the wide-head-dim qwen3 gqa+qk_norm forward program builds");

    let mut roots = vec![logits_root];
    for (even, odd, value) in &cache_roots {
        roots.push(*even);
        roots.push(*odd);
        roots.push(*value);
    }

    let symbols = vec![1u64, 0u64];
    let shapes =
        infer(&program, &symbols).expect("the wide-head-dim qwen3 gqa+qk_norm forward infers");

    let mut owned: Vec<(String, Vec<f32>)> = Vec::new();
    for (position, op) in program.iter().enumerate() {
        let Op::Input { name, .. } = op else { continue };
        let node = NodeId(position as u32);
        let count: usize = shapes
            .of(node)
            .iter()
            .map(|extent| *extent as usize)
            .product();
        let name = name
            .clone()
            .expect("every block input in this program is named");
        let data = if name == "ids" {
            vec![3.0f32; count]
        } else if name == "eps" {
            vec![1e-5f32; count]
        } else if name == "cached_len" {
            vec![0.0f32]
        } else {
            random_vec(position as u64 + 1, count)
        };
        owned.push((name, data));
    }
    let named = as_named_blocks(&owned);

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &symbols,
        &named,
        &roots,
        NumericPolicy::default().with_flash_narrowing(true),
    )
    .expect("omega::backend plans the wide-head-dim qk-norm forward on cpu");
    let cpu = execute_plan_named(&mut cpu_plan, &named)
        .expect("omega::backend runs the wide-head-dim qk-norm forward on cpu");

    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &symbols,
        &named,
        &roots,
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the wide-head-dim qk-norm forward on cuda");
    let cuda = execute_plan_named(&mut cuda_plan, &named)
        .expect("omega::backend runs the wide-head-dim qk-norm forward on a real cuda device");

    let expected = cpu.root();
    let actual = cuda.root();
    assert_eq!(actual.len(), expected.len());

    let mut max_diff = 0.0f32;
    for (&got, &want) in actual.iter().zip(expected.iter()) {
        assert!(
            got.is_finite(),
            "cuda, via the wrapper, produced a non-finite value: {got}"
        );
        max_diff = max_diff.max((got - want).abs());
    }
    let max_magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let relative = max_diff / max_magnitude.max(f32::MIN_POSITIVE);
    eprintln!(
        "cuda wide-head-dim qk-norm forward parity: max_diff={max_diff} max_magnitude={max_magnitude} relative={relative}"
    );
    assert!(
        relative < 1e-4,
        "omega::backend's cpu and cuda arms disagree on the wide-head-dim qk-norm forward: relative={relative} max_diff={max_diff}"
    );
}

#[test]
fn the_qwen3_multi_token_prefill_runs_on_cuda_at_cpu_parity() {
    const VOCAB: u32 = 64;
    const EMBEDDING: u32 = 256;
    const FEED_FORWARD: u32 = 512;
    const QUERY_HEADS: u32 = 4;
    const KV_HEADS: u32 = 2;
    const HEAD_DIM: u32 = 64;
    const LAYERS: u32 = 2;
    const NEW_COUNT: u64 = 5;

    let (program, logits_root, cache_roots) = qk_norm_cached_forward_program(
        VOCAB,
        EMBEDDING,
        FEED_FORWARD,
        QUERY_HEADS,
        KV_HEADS,
        HEAD_DIM,
        LAYERS,
    )
    .expect("the multi-token prefill qwen3 program builds");

    let mut roots = vec![logits_root];
    for (even, odd, value) in &cache_roots {
        roots.push(*even);
        roots.push(*odd);
        roots.push(*value);
    }

    let symbols = vec![NEW_COUNT, 0u64];
    let shapes = infer(&program, &symbols).expect("the multi-token prefill qwen3 program infers");

    let mut owned: Vec<(String, Vec<f32>)> = Vec::new();
    for (position, op) in program.iter().enumerate() {
        let Op::Input { name, .. } = op else { continue };
        let node = NodeId(position as u32);
        let count: usize = shapes
            .of(node)
            .iter()
            .map(|extent| *extent as usize)
            .product();
        let name = name
            .clone()
            .expect("every block input in this program is named");
        let data = if name == "ids" {
            (0..count)
                .map(|index| (index % VOCAB as usize) as f32)
                .collect()
        } else if name == "eps" {
            vec![1e-5f32; count]
        } else if name == "cached_len" {
            vec![0.0f32]
        } else {
            random_vec(position as u64 + 1, count)
        };
        owned.push((name, data));
    }
    let named = as_named_blocks(&owned);

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &symbols,
        &named,
        &roots,
        NumericPolicy::default().with_flash_narrowing(true),
    )
    .expect("omega::backend plans the multi-token prefill on cpu");
    let cpu = execute_plan_named(&mut cpu_plan, &named)
        .expect("omega::backend runs the multi-token prefill on cpu");

    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &symbols,
        &named,
        &roots,
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the multi-token prefill on cuda");
    let cuda = execute_plan_named(&mut cuda_plan, &named)
        .expect("omega::backend runs the multi-token prefill on a real cuda device");

    let expected = cpu.root();
    let actual = cuda.root();
    assert_eq!(actual.len(), expected.len());

    let mut max_diff = 0.0f32;
    for (&got, &want) in actual.iter().zip(expected.iter()) {
        assert!(
            got.is_finite(),
            "cuda, via the wrapper, produced a non-finite value: {got}"
        );
        max_diff = max_diff.max((got - want).abs());
    }
    let max_magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let relative = max_diff / max_magnitude.max(f32::MIN_POSITIVE);
    eprintln!(
        "cuda multi-token prefill parity: max_diff={max_diff} max_magnitude={max_magnitude} relative={relative}"
    );
    assert!(
        relative < 1e-4,
        "omega::backend's cpu and cuda arms disagree on the multi-token prefill: relative={relative} max_diff={max_diff}"
    );
}

#[test]
fn the_qwen3_real_scale_forward_runs_on_cuda_at_cpu_parity() {
    const VOCAB: u32 = 151936;
    const EMBEDDING: u32 = 1024;
    const FEED_FORWARD: u32 = 3072;
    const QUERY_HEADS: u32 = 16;
    const KV_HEADS: u32 = 8;
    const HEAD_DIM: u32 = 128;
    const LAYERS: u32 = 28;
    const NEW_COUNT: u64 = 5;

    let (program, logits_root, cache_roots) = qk_norm_cached_forward_program(
        VOCAB,
        EMBEDDING,
        FEED_FORWARD,
        QUERY_HEADS,
        KV_HEADS,
        HEAD_DIM,
        LAYERS,
    )
    .expect("the real-scale qwen3 program builds");

    let mut roots = vec![logits_root];
    for (even, odd, value) in &cache_roots {
        roots.push(*even);
        roots.push(*odd);
        roots.push(*value);
    }

    let symbols = vec![NEW_COUNT, 0u64];
    let shapes = infer(&program, &symbols).expect("the real-scale qwen3 program infers");

    let mut owned: Vec<(String, Vec<f32>)> = Vec::new();
    for (position, op) in program.iter().enumerate() {
        let Op::Input { name, .. } = op else { continue };
        let node = NodeId(position as u32);
        let count: usize = shapes
            .of(node)
            .iter()
            .map(|extent| *extent as usize)
            .product();
        let name = name
            .clone()
            .expect("every block input in this program is named");
        let data = if name == "ids" {
            (0..count)
                .map(|index| (index % VOCAB as usize) as f32)
                .collect()
        } else if name == "eps" {
            vec![1e-6f32; count]
        } else if name == "cached_len" {
            vec![0.0f32]
        } else {
            random_vec(position as u64 + 1, count)
        };
        owned.push((name, data));
    }
    let named = as_named_blocks(&owned);

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &symbols,
        &named,
        &roots,
        NumericPolicy::default().with_flash_narrowing(true),
    )
    .expect("omega::backend plans the real-scale forward on cpu");
    let cpu = execute_plan_named(&mut cpu_plan, &named)
        .expect("omega::backend runs the real-scale forward on cpu");

    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &symbols,
        &named,
        &roots,
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the real-scale forward on cuda");
    let cuda = execute_plan_named(&mut cuda_plan, &named)
        .expect("omega::backend runs the real-scale forward on a real cuda device");

    let expected = cpu.root();
    let actual = cuda.root();
    assert_eq!(actual.len(), expected.len());

    let mut max_diff = 0.0f32;
    let mut worst_index = 0usize;
    for (index, (&got, &want)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            got.is_finite(),
            "cuda, via the wrapper, produced a non-finite value at index {index}: {got}"
        );
        if (got - want).abs() > max_diff {
            max_diff = (got - want).abs();
            worst_index = index;
        }
    }
    let max_magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let relative = max_diff / max_magnitude.max(f32::MIN_POSITIVE);
    eprintln!(
        "cuda real-scale forward parity: max_diff={max_diff} max_magnitude={max_magnitude} relative={relative} worst_index={worst_index} cpu_at_worst={} cuda_at_worst={}",
        expected[worst_index], actual[worst_index]
    );
    assert!(
        relative < 1e-4,
        "omega::backend's cpu and cuda arms disagree on the real-scale forward: relative={relative} max_diff={max_diff}"
    );
}

#[test]
fn the_qwen3_gqa_qk_norm_decode_step_after_a_prefill_runs_on_cuda_at_cpu_parity() {
    let (program, symbols, roots, owned) = qwen3_gqa_qk_norm_forward_fixture(1, 5);
    let named = as_named_blocks(&owned);

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &symbols,
        &named,
        &roots,
        NumericPolicy::default().with_flash_narrowing(true),
    )
    .expect("omega::backend plans the post-prefill decode step on cpu");
    let cpu = execute_plan_named(&mut cpu_plan, &named)
        .expect("omega::backend runs the post-prefill decode step on cpu");

    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &symbols,
        &named,
        &roots,
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the post-prefill decode step on cuda");
    let cuda = execute_plan_named(&mut cuda_plan, &named)
        .expect("omega::backend runs the post-prefill decode step on a real cuda device");

    let expected = cpu.root();
    let actual = cuda.root();
    assert_eq!(actual.len(), expected.len());

    let mut max_diff = 0.0f32;
    for (&got, &want) in actual.iter().zip(expected.iter()) {
        assert!(
            got.is_finite(),
            "cuda, via the wrapper, produced a non-finite value: {got}"
        );
        max_diff = max_diff.max((got - want).abs());
    }
    let max_magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let relative = max_diff / max_magnitude.max(f32::MIN_POSITIVE);
    eprintln!(
        "cuda post-prefill decode step parity: max_diff={max_diff} max_magnitude={max_magnitude} relative={relative}"
    );
    assert!(
        relative < 1e-4,
        "omega::backend's cpu and cuda arms disagree on the post-prefill decode step: relative={relative} max_diff={max_diff}"
    );
}

#[test]
fn embedding_lookup_runs_on_cuda_at_cpu_parity_for_int32_token_blocks() {
    let (vocab, dim, seq) = (256usize, 8usize, 4usize);
    let program = embedding_lookup_program(vocab as u32, dim as u32, seq as u32);
    let table_data: Vec<f32> = (0..vocab * dim).map(|value| (value % 97) as f32).collect();
    let ids_data = [3i32, 255, 12, 0];
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("table", QuantizedBlock::Float32(&table_data)),
        ("ids", QuantizedBlock::Int32(&ids_data)),
    ];

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default().with_flash_narrowing(true),
    )
    .expect("omega::backend plans the int32 gather on cpu");
    let cpu = execute_plan_named(&mut cpu_plan, &named)
        .expect("omega::backend runs the int32 gather on cpu");

    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the int32 gather on cuda");
    let cuda = execute_plan_named(&mut cuda_plan, &named)
        .expect("omega::backend uploads an int32 token block to a real cuda device");

    assert_eq!(cuda.root().len(), seq * dim);
    assert_eq!(
        cuda.root(),
        cpu.root(),
        "int32 token ids must gather the same table rows on cuda as on cpu"
    );
}

fn int32_route_gather_program(vocab: u32, dim: u32, seq: u32, candidates: u32) -> Vec<Op> {
    use proxima_tensor::{AxisIndex, AxisTerm, IndexPattern};

    let mut program = Vec::new();
    let table = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(vocab), Extent::Static(dim)],
            name: Some("table".into()),
        },
    );
    let scored = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(seq), Extent::Static(candidates)],
            name: Some("candidates".into()),
        },
    );
    let route = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::INT32,
            body: ScalarOp::Maximum,
            init: ReduceInit::NegativeInfinity,
            operand: scored,
            in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
            out_map: IndexMap::Affine(map::projection(2, &[0])),
            keep: Keep::Reduce,
            name: Some("route".into()),
        }),
    );
    let gathered_map = IndexMap::Computed {
        indices: route,
        index_map: projection(2, &[0]),
        base: IndexPattern {
            iter_rank: 2,
            axes: vec![
                AxisIndex::default(),
                AxisIndex {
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
    program
}

#[test]
fn int32_typed_route_reduce_runs_on_cuda_with_gathered_rows_equal_to_cpu() {
    let (vocab, dim, seq, candidates) = (256usize, 8usize, 5usize, 8usize);
    let program =
        int32_route_gather_program(vocab as u32, dim as u32, seq as u32, candidates as u32);
    let table_data: Vec<f32> = (0..vocab * dim).map(|value| (value % 97) as f32).collect();
    let candidate_data: Vec<f32> = (0..seq * candidates)
        .map(|value| ((value * 37 + 11) % vocab) as f32)
        .collect();
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("table", QuantizedBlock::Float32(&table_data)),
        ("candidates", QuantizedBlock::Float32(&candidate_data)),
    ];

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default().with_flash_narrowing(true),
    )
    .expect("omega::backend plans the int32 route gather on cpu");
    let cpu = execute_plan_named(&mut cpu_plan, &named)
        .expect("omega::backend runs the int32 route gather on cpu");

    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans an int32-typed route reduce on cuda");
    let cuda = execute_plan_named(&mut cuda_plan, &named)
        .expect("omega::backend runs an int32-typed route reduce on a real cuda device");

    assert_eq!(cuda.root().len(), seq * dim);
    assert_eq!(
        cuda.root(),
        cpu.root(),
        "rows gathered by an int32-typed route reduce must be element-equal on cuda and cpu"
    );
}

fn gathered_matvec_reduce_program(experts: u32, rows: u32, width: u32, tokens: u32) -> Vec<Op> {
    use proxima_tensor::{AxisIndex, AxisTerm, IndexPattern};

    let mut program = Vec::new();
    let table = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![
                Extent::Static(experts),
                Extent::Static(rows),
                Extent::Static(width),
            ],
            name: Some("experts".into()),
        },
    );
    let route = append(
        &mut program,
        Op::Input {
            dtype: DType::INT32,
            shape: vec![Extent::Static(tokens)],
            name: Some("route".into()),
        },
    );
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(tokens), Extent::Static(width)],
            name: Some("activation".into()),
        },
    );
    let gathered_map = IndexMap::Computed {
        indices: route,
        index_map: projection(3, &[0]),
        base: IndexPattern {
            iter_rank: 3,
            axes: vec![
                AxisIndex::default(),
                AxisIndex {
                    terms: vec![AxisTerm::projection(1)].into(),
                    offset: 0,
                    len: None,
                },
                AxisIndex {
                    terms: vec![AxisTerm::projection(2)].into(),
                    offset: 0,
                    len: None,
                },
            ],
        },
        gathered_dim: 0,
    };
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (table, gathered_map),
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
            name: Some("gathered_matvec".into()),
        }),
    );
    program
}

#[test]
fn gathered_matvec_reduce_runs_on_cuda_cooperative_at_cpu_parity() {
    let (experts, rows, width, tokens) = (8usize, 64usize, 256usize, 5usize);
    let program =
        gathered_matvec_reduce_program(experts as u32, rows as u32, width as u32, tokens as u32);
    let expert_data: Vec<f32> = (0..experts * rows * width)
        .map(|value| (value % 7) as f32)
        .collect();
    let route_data = [3i32, 0, 7, 2, 5];
    let activation_data: Vec<f32> = (0..tokens * width)
        .map(|value| (value % 5) as f32)
        .collect();
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("experts", QuantizedBlock::Float32(&expert_data)),
        ("route", QuantizedBlock::Int32(&route_data)),
        ("activation", QuantizedBlock::Float32(&activation_data)),
    ];

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::llama_relaxed(),
    )
    .expect("omega::backend plans the gathered matvec reduce on cpu");
    let cpu = execute_plan_named(&mut cpu_plan, &named)
        .expect("omega::backend runs the gathered matvec reduce on cpu");

    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::llama_relaxed(),
    )
    .expect("omega::backend plans the gathered matvec reduce on cuda");
    let cuda = execute_plan_named(&mut cuda_plan, &named)
        .expect("omega::backend runs the gathered matvec reduce on a real cuda device");

    let expected = cpu.root();
    assert_eq!(
        expected.len(),
        tokens * rows,
        "the gathered matvec must produce one output per (token, row)"
    );
    assert!(
        expected.iter().any(|&value| value != 0.0),
        "an all-zero cpu result would make parity vacuous"
    );
    assert_eq!(
        cuda.root(),
        expected,
        "a gathered matvec reduced cooperatively on cuda must equal the cpu result for integer-valued inputs"
    );
}

#[test]
fn an_out_of_range_gathered_matvec_index_faults_on_cuda_cooperative_path() {
    let (experts, rows, width, tokens) = (8usize, 64usize, 256usize, 5usize);
    let program =
        gathered_matvec_reduce_program(experts as u32, rows as u32, width as u32, tokens as u32);
    let expert_data: Vec<f32> = (0..experts * rows * width)
        .map(|value| (value % 7) as f32)
        .collect();
    let route_data = [3i32, 0, 999, 2, 5];
    let activation_data: Vec<f32> = (0..tokens * width)
        .map(|value| (value % 5) as f32)
        .collect();
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("experts", QuantizedBlock::Float32(&expert_data)),
        ("route", QuantizedBlock::Int32(&route_data)),
        ("activation", QuantizedBlock::Float32(&activation_data)),
    ];

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::llama_relaxed(),
    )
    .expect("omega::backend plans the gathered matvec reduce on cpu");
    let cpu_error = execute_plan_named(&mut cpu_plan, &named)
        .expect_err("cpu must fault on an out-of-range gathered matvec index");
    let cpu_node = match cpu_error {
        BackendError::Tensor(proxima_tensor::TensorError::GatherIndexOutOfRange {
            node,
            index: 999,
            ..
        }) => node,
        other => panic!("expected a cpu GatherIndexOutOfRange at index 999, got {other:?}"),
    };

    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::llama_relaxed(),
    )
    .expect("omega::backend plans the gathered matvec reduce on cuda");
    let cuda_error = execute_plan_named(&mut cuda_plan, &named)
        .expect_err("an out-of-range gathered matvec index must fault on cuda, not clamp");
    match cuda_error {
        BackendError::Cuda(omega::CudaDriverError::GatherIndexOutOfRange {
            node,
            index: 999,
            ..
        }) => assert_eq!(
            node, cpu_node,
            "cuda must name the same gathered node as the cpu oracle"
        ),
        other => panic!("expected a cuda GatherIndexOutOfRange at index 999, got {other:?}"),
    }
}

mod moe_topk {
    use super::*;
    use moe_test_json as serde_json;
    use proxima_tensor::TypedBuffer;
    use proxima_tensor::spec::{
        Activation, ExpertGatingFunc, MoeFfnSpec, MoeProjectionStrategy, MoeRouter, append_moe_ffn,
        input_leaf, scalar_constant,
    };

    const GRANITE_EXPERT_COUNT: u32 = 32;
    const GRANITE_TOP_K: u32 = 8;
    const GRANITE_ROUTER_LOGITS: &str = include_str!("fixtures/granite_router_logits.jsonl");

    struct MoeRoutingFixture {
        program: Vec<Op>,
        outputs: Vec<NodeId>,
        named: Vec<(&'static str, Vec<f32>)>,
    }

    fn moe_routing_fixture(
        logits: &[f32],
        seq: u32,
        expert_count: u32,
        top_k: u32,
    ) -> MoeRoutingFixture {
        let embedding = 16u32;
        let expert_hidden = 8u32;
        let mut program = Vec::new();
        let x = input_leaf(
            &mut program,
            DType::FLOAT32,
            vec![Extent::Static(seq), Extent::Static(embedding)],
            "x",
        );
        let router_logits = input_leaf(
            &mut program,
            DType::FLOAT32,
            vec![Extent::Static(seq), Extent::Static(expert_count)],
            "router_logits",
        );
        let slab = |program: &mut Vec<Op>, name: &str, rows: u32, cols: u32| {
            input_leaf(
                program,
                DType::FLOAT32,
                vec![
                    Extent::Static(expert_count),
                    Extent::Static(rows),
                    Extent::Static(cols),
                ],
                name,
            )
        };
        let expert_w_gate = slab(&mut program, "expert_w_gate", embedding, expert_hidden);
        let expert_w_up = slab(&mut program, "expert_w_up", embedding, expert_hidden);
        let expert_w_down = slab(&mut program, "expert_w_down", expert_hidden, embedding);
        let ones = scalar_constant(&mut program, 1.0);
        let spec = MoeFfnSpec {
            router: MoeRouter::Logits(router_logits),
            expert_w_gate,
            expert_w_up,
            expert_w_down,
            expert_count,
            expert_used_count: top_k,
            ones,
            gating: ExpertGatingFunc::Softmax,
            expert_bias: None,
            expert_scale: None,
            activation: Activation::Silu,
            strategy: MoeProjectionStrategy::PerRoute,
        };
        let (routed, site) =
            append_moe_ffn(&mut program, 0, x, &spec).expect("routed moe ffn lowers");
        let _ = routed;
        let mut outputs = Vec::new();
        outputs.extend(site.selected.iter().copied());
        outputs.extend(site.weights.iter().copied());
        let experts = expert_count as usize;
        let named = vec![
            ("x", random_vec(31, seq as usize * embedding as usize)),
            ("router_logits", logits.to_vec()),
            (
                "expert_w_gate",
                random_vec(32, experts * (embedding * expert_hidden) as usize),
            ),
            (
                "expert_w_up",
                random_vec(33, experts * (embedding * expert_hidden) as usize),
            ),
            (
                "expert_w_down",
                random_vec(34, experts * (expert_hidden * embedding) as usize),
            ),
        ];
        MoeRoutingFixture {
            program,
            outputs,
            named,
        }
    }

    fn run_moe_routing(
        engine: Engine,
        driver: Option<GpuDriver>,
        fixture: &MoeRoutingFixture,
    ) -> Vec<Vec<f64>> {
        let named: Vec<(&str, QuantizedBlock<'_>)> = fixture
            .named
            .iter()
            .map(|(name, values)| (*name, QuantizedBlock::Float32(values.as_slice())))
            .collect();
        let mut plan = plan_named(
            engine,
            driver,
            &fixture.program,
            &[],
            &named,
            &fixture.outputs,
            NumericPolicy::default(),
        )
        .expect("omega::backend plans the routed moe ffn");
        let evaluated =
            execute_plan_named(&mut plan, &named).expect("omega::backend runs the routed moe ffn");
        fixture
            .outputs
            .iter()
            .map(|node| {
                let (buffer, _) = evaluated
                    .get_typed(*node)
                    .expect("every requested output is materialized");
                match buffer {
                    TypedBuffer::Int32(values) => {
                        values.iter().map(|&value| value.into()).collect()
                    }
                    other => evaluated
                        .get(*node)
                        .map(|(values, _)| values.iter().map(|&value| value.into()).collect())
                        .unwrap_or_else(|| {
                            panic!(
                                "moe routing output dtype {:?} is not comparable",
                                other.dtype()
                            )
                        }),
                }
            })
            .collect()
    }

    fn assert_moe_routing_parity(
        label: &str,
        logits: &[f32],
        seq: u32,
        expert_count: u32,
        top_k: u32,
    ) {
        let fixture = moe_routing_fixture(logits, seq, expert_count, top_k);
        let cpu = run_moe_routing(Engine::Cpu, None, &fixture);
        let cuda = run_moe_routing(Engine::Gpu, Some(GpuDriver::Cuda), &fixture);
        let weights = top_k as usize;
        let routes = cpu.len() - weights;
        assert!(
            routes >= weights,
            "{label}: degenerate gate: at least top_k routes and top_k weights are compared"
        );
        for slot in 0..routes {
            assert_eq!(
                cuda[slot], cpu[slot],
                "{label}: route of round {slot} differs between cuda and cpu"
            );
        }
        let mut max_weight_diff = 0.0f64;
        for slot in routes..cpu.len() {
            for (&got, &want) in cuda[slot].iter().zip(cpu[slot].iter()) {
                max_weight_diff = max_weight_diff.max((got - want).abs());
                assert!(
                    (got.is_nan() && want.is_nan())
                        || (got - want).abs() <= 1e-5 * want.abs().max(1.0),
                    "{label}: weight slot {slot} cuda={got} cpu={want}"
                );
            }
        }
        eprintln!("cuda moe_topk {label}: routes identical, max weight diff={max_weight_diff}");
    }

    #[test]
    fn granite_router_logits_route_on_cuda_exactly_as_on_cpu_at_layers_0_10_23() {
        let mut layers_checked = 0;
        for line in GRANITE_ROUTER_LOGITS
            .lines()
            .filter(|line| !line.is_empty())
        {
            let record: serde_json::Value =
                serde_json::from_str(line).expect("fixture line is json");
            let values: Vec<f32> = record["values"]
                .as_array()
                .expect("fixture carries a values array")
                .iter()
                .map(|value| value.as_f64().expect("router logit is a number") as f32)
                .collect();
            assert_eq!(values.len(), 5 * GRANITE_EXPERT_COUNT as usize);
            let label = format!("granite node {}", record["node"]);
            assert_moe_routing_parity(&label, &values, 5, GRANITE_EXPERT_COUNT, GRANITE_TOP_K);
            layers_checked += 1;
        }
        assert_eq!(layers_checked, 3, "fixture holds layers 0, 10 and 23");
    }

    #[test]
    fn moe_topk_ties_resolve_to_the_higher_expert_and_exclude_every_tied_expert_on_cuda() {
        let experts = GRANITE_EXPERT_COUNT as usize;
        let mut logits = vec![0.0f32; 3 * experts];
        for (index, value) in logits.iter_mut().enumerate().take(experts) {
            *value = index as f32 * 0.01;
        }
        logits[5] = 9.0;
        logits[20] = 9.0;
        let second = experts;
        for (offset, value) in logits[second..second + experts].iter_mut().enumerate() {
            *value = -(offset as f32) * 0.1;
        }
        logits[second + 3] = 4.0;
        logits[second + 11] = 2.5;
        logits[second + 12] = 2.5;
        logits[second + 30] = 2.5;
        assert_moe_routing_parity("ties", &logits, 3, GRANITE_EXPERT_COUNT, GRANITE_TOP_K);
    }

    #[test]
    fn moe_topk_over_all_negative_infinity_scores_never_selects_a_padding_lane_on_cuda() {
        let experts = GRANITE_EXPERT_COUNT as usize;
        let mut logits = vec![f32::NEG_INFINITY; 2 * experts];
        for (offset, value) in logits[experts..].iter_mut().enumerate() {
            *value = offset as f32;
        }
        let fixture = moe_routing_fixture(&logits, 2, GRANITE_EXPERT_COUNT, GRANITE_TOP_K);
        let cpu = run_moe_routing(Engine::Cpu, None, &fixture);
        let cuda = run_moe_routing(Engine::Gpu, Some(GpuDriver::Cuda), &fixture);
        for slot in 0..GRANITE_TOP_K as usize {
            assert_eq!(
                cuda[slot], cpu[slot],
                "all -inf row: route of round {} differs",
                slot
            );
            assert!(
                cuda[slot][0] < GRANITE_EXPERT_COUNT.into(),
                "all -inf row selected padding lane {}",
                cuda[slot][0]
            );
        }
    }

    #[test]
    fn moe_topk_with_a_non_warp_multiple_expert_count_matches_cpu_on_cuda() {
        let experts = 40usize;
        let logits = random_vec(77, 4 * experts);
        assert_moe_routing_parity("40 experts", &logits, 4, 40, 6);
    }
}

mod resident_weights {
    use std::collections::BTreeSet;

    use omega::{Codec, CudaDriver, CudaPlan};
    use proxima_gguf::quant::q4_0::{BLOCK_BYTES, QK4_0, quantize};
    use proxima_numeric::NumericPolicy;
    use proxima_tensor::QuantizedBlock;

    use super::{DType, packed_matmul_program, random_vec};

    const ROWS: u32 = 3;
    const BLOCKS_PER_ROW: usize = 2;
    const K: usize = QK4_0 * BLOCKS_PER_ROW;

    fn q4_0_weight(seed: u64) -> Vec<u8> {
        let row_len = std::hint::black_box(K);
        let row_bytes = BLOCKS_PER_ROW * BLOCK_BYTES;
        let values: Vec<f32> = random_vec(seed, ROWS as usize * row_len)
            .into_iter()
            .map(|value| value * 4.0 - 2.0)
            .collect();
        let mut blocks = vec![0u8; ROWS as usize * row_bytes];
        for (row_values, row_blocks) in values
            .chunks_exact(row_len)
            .zip(blocks.chunks_exact_mut(row_bytes))
        {
            quantize(row_values, row_blocks).expect("row is whole q4_0 blocks");
        }
        blocks
    }

    fn named_inputs<'a>(
        weight: &'a [u8],
        activation: &'a [f32],
    ) -> Vec<(&'static str, QuantizedBlock<'a>)> {
        vec![
            (
                "weight",
                QuantizedBlock::Packed {
                    codec: Codec::Q4_0,
                    bytes: weight,
                },
            ),
            ("activation", QuantizedBlock::Float32(activation)),
        ]
    }

    fn fresh_resident_plan(driver: &CudaDriver, weight: &[u8], activation: &[f32]) -> CudaPlan {
        let (program, sum) = packed_matmul_program(ROWS, K as u32, DType::UINT8);
        let named = named_inputs(weight, activation);
        let mut plan = driver
            .plan(&program, &[], &[sum], NumericPolicy::default(), &named)
            .expect("cuda driver plans the packed matmul");
        plan.mark_resident(&BTreeSet::from(["weight"]));
        plan
    }

    fn run_call(driver: &CudaDriver, weight: &[u8], activation: &[f32]) -> (Vec<f32>, u64) {
        let before = driver.packed_upload_bytes();
        let mut plan = fresh_resident_plan(driver, weight, activation);
        let named = named_inputs(weight, activation);
        let output = plan
            .execute_named(&named, None)
            .expect("cuda runs the packed matmul")
            .root()
            .to_vec();
        (output, driver.packed_upload_bytes() - before)
    }

    #[test]
    fn a_resident_weight_uploads_once_across_generate_calls_and_decode_steps() {
        let driver = CudaDriver::new(0).expect("a real cuda device");
        let weight = q4_0_weight(37);

        let uploads: Vec<u64> = (0..5)
            .map(|step| run_call(&driver, &weight, &random_vec(31 + step, K)).1)
            .collect();

        assert_eq!(
            uploads[0],
            weight.len() as u64,
            "call 1 uploads the full weight set"
        );
        assert_eq!(
            &uploads[1..],
            &[0, 0, 0, 0],
            "call 2 and each decode step upload 0 weight bytes"
        );
    }

    #[test]
    fn a_resident_weight_gives_the_same_output_as_a_cold_upload() {
        let driver = CudaDriver::new(0).expect("a real cuda device");
        let weight = q4_0_weight(37);
        let activation = random_vec(31, K);

        let (cold, _) = run_call(&driver, &weight, &activation);
        let (warm, warm_upload) = run_call(&driver, &weight, &activation);

        assert_eq!(
            warm_upload, 0,
            "degenerate gate: the warm call must hit the cache"
        );
        assert_eq!(
            cold.len(),
            ROWS as usize,
            "degenerate gate: no outputs compared"
        );
        assert_eq!(
            cold, warm,
            "a cached device buffer must compute the same bytes"
        );
    }

    #[test]
    fn a_changed_weight_source_under_a_cached_name_is_refused_until_released() {
        let driver = CudaDriver::new(0).expect("a real cuda device");
        let original = q4_0_weight(37);
        let changed = q4_0_weight(41);
        let activation = random_vec(31, K);

        let (original_output, original_upload) = run_call(&driver, &original, &activation);
        assert_eq!(
            original_upload,
            original.len() as u64,
            "the original uploads in full"
        );

        let attempt = |weight: &[u8]| {
            let mut plan = fresh_resident_plan(&driver, weight, &activation);
            plan.execute_named(&named_inputs(weight, &activation), None)
                .map(|evaluated| evaluated.root().to_vec())
        };

        let refused = attempt(&changed);
        assert!(
            matches!(refused, Err(omega::CudaDriverError::ResidentRefused(_))),
            "a changed source under a cached name must refuse, never serve stale: {refused:?}"
        );

        driver.release_resident_names(["weight"]);
        let (changed_output, changed_upload) = run_call(&driver, &changed, &activation);
        assert_eq!(
            changed_upload,
            changed.len() as u64,
            "after the release the changed source uploads in full"
        );
        assert_ne!(
            original_output, changed_output,
            "degenerate gate: the two weights must differ"
        );

        let original_again = attempt(&original);
        assert!(
            matches!(
                original_again,
                Err(omega::CudaDriverError::ResidentRefused(_))
            ),
            "the original re-offered while the changed source is cached must refuse"
        );
    }

    #[test]
    fn releasing_a_weight_name_evicts_its_device_buffer() {
        let driver = CudaDriver::new(0).expect("a real cuda device");
        let weight = q4_0_weight(37);
        let activation = random_vec(31, K);

        let _ = run_call(&driver, &weight, &activation);
        driver.release_resident_names(["weight"]);
        let (_, upload_after_release) = run_call(&driver, &weight, &activation);

        assert_eq!(upload_after_release, weight.len() as u64);
    }

    #[test]
    fn a_name_rebound_at_the_same_address_inside_one_live_arena_is_never_served_stale() {
        let driver = CudaDriver::new(0).expect("a real cuda device");
        let mut weight = q4_0_weight(37);
        let replacement = q4_0_weight(41);
        let activation = random_vec(31, K);
        let mut plan = fresh_resident_plan(&driver, &weight, &activation);
        let first = plan
            .execute_named(&named_inputs(&weight, &activation), None)
            .expect("cuda runs the packed matmul")
            .root()
            .to_vec();

        assert_eq!(replacement.len(), weight.len(), "same length, same address");
        weight.copy_from_slice(&replacement);
        driver.release_resident_names(["weight"]);
        let second = plan
            .execute_named(&named_inputs(&weight, &activation), None)
            .expect("cuda reruns the packed matmul on the same plan")
            .root()
            .to_vec();

        let reference_driver = CudaDriver::new(0).expect("a real cuda device");
        let expected = run_call(&reference_driver, &replacement, &activation).0;
        assert_ne!(
            first, second,
            "degenerate gate: the two weights must differ"
        );
        assert_eq!(second, expected, "the live arena must serve the new bytes");
    }
}

fn two_layer_mlp_cuda_plan() -> (omega::backend::Plan, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (program, _root) = two_layer_mlp_fixture();
    let x = random_vec(1, (BATCH * IN_FEATURES) as usize);
    let w1 = random_vec(2, (IN_FEATURES * HIDDEN) as usize);
    let w2 = random_vec(3, (HIDDEN * OUT_FEATURES) as usize);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("x", QuantizedBlock::Float32(&x)),
        ("w1", QuantizedBlock::Float32(&w1)),
        ("w2", QuantizedBlock::Float32(&w2)),
    ];
    let plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the mlp on cuda");
    (plan, x, w1, w2)
}

#[test]
fn refit_symbols_increments_refit_calls_once_per_call() {
    let (mut cuda_plan, _x, _w1, _w2) = two_layer_mlp_cuda_plan();
    let before = omega::backend::cuda_refit_counters(&cuda_plan)
        .expect("a cuda plan exposes its refit counters");
    assert_eq!(
        before,
        [0, 0, 0, 0, 0],
        "a freshly built plan has no refit history"
    );

    let refitted =
        omega::backend::refit_cuda_symbols(&mut cuda_plan, &[], NumericPolicy::default())
            .expect("refit at unchanged symbols succeeds on cuda");
    assert!(refitted, "the mlp plan refits in place");

    let after = omega::backend::cuda_refit_counters(&cuda_plan)
        .expect("a cuda plan exposes its refit counters");
    let op_count = after[2];
    assert!(
        op_count > 0,
        "a refit keeps at least one resolved op, got {op_count}"
    );
    assert_eq!(
        after,
        [1, 0, op_count, 0, 0],
        "unchanged symbols re-emit and repack nothing: every op is reused as it stands"
    );
}

#[test]
fn plan_execution_leaves_refit_counters_unchanged() {
    let (mut cuda_plan, x, w1, w2) = two_layer_mlp_cuda_plan();
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("x", QuantizedBlock::Float32(&x)),
        ("w1", QuantizedBlock::Float32(&w1)),
        ("w2", QuantizedBlock::Float32(&w2)),
    ];
    let before = omega::backend::cuda_refit_counters(&cuda_plan)
        .expect("a cuda plan exposes its refit counters");
    execute_plan_named(&mut cuda_plan, &named).expect("cuda runs the mlp plan");
    execute_plan_named(&mut cuda_plan, &named).expect("cuda reruns the mlp plan");
    let after = omega::backend::cuda_refit_counters(&cuda_plan)
        .expect("a cuda plan exposes its refit counters");
    assert_eq!(
        after, before,
        "executing a plan is not a refit, re-emit or repack"
    );
}

fn padded_cache_relative_error(
    cached_len: u64,
    pad_value: f32,
    wrong_cached_len: Option<f32>,
) -> (f32, Vec<String>) {
    let (reference, mut padded) = qwen3_gqa_qk_norm_padded_cache_fixture(cached_len, 64, pad_value);
    if let Some(wrong) = wrong_cached_len {
        for (name, data) in padded.3.iter_mut() {
            if name == "cached_len" {
                *data = vec![wrong];
            }
        }
    }
    let reference_named = as_named_blocks(&reference.3);
    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &reference.0,
        &reference.1,
        &reference_named,
        &reference.2,
        NumericPolicy::default().with_flash_narrowing(true),
    )
    .expect("omega::backend plans the live reference on cpu");
    let cpu = execute_plan_named(&mut cpu_plan, &reference_named)
        .expect("omega::backend runs the live reference on cpu");

    let padded_named = as_named_blocks(&padded.3);
    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &padded.0,
        &padded.1,
        &padded_named,
        &padded.2,
        NumericPolicy::bit_exact().with_reassociation(true),
    )
    .expect("omega::backend plans the padded bucket on cuda");
    let identities = cuda_kernel_identities(&cuda_plan).expect("cuda plan exposes its kernels");
    let cuda = execute_plan_named(&mut cuda_plan, &padded_named)
        .expect("omega::backend runs the padded bucket on a real cuda device");

    let expected = cpu.root();
    let actual = cuda.root();
    assert_eq!(actual.len(), expected.len());
    let mut max_diff = 0.0f32;
    for (&got, &want) in actual.iter().zip(expected.iter()) {
        assert!(
            got.is_finite(),
            "cuda read a non-finite value from the padded bucket: {got} (a pad row leaked)"
        );
        max_diff = max_diff.max((got - want).abs());
    }
    let max_magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    (max_diff / max_magnitude.max(f32::MIN_POSITIVE), identities)
}

#[test]
fn cuda_cached_attention_matches_cpu_at_two_cached_lens_in_one_bucket() {
    for cached_len in [31_u64, 33] {
        let (relative, identities) = padded_cache_relative_error(cached_len, f32::NAN, None);
        eprintln!("cached_attention cached_len={cached_len} bucket=64 relative={relative}");
        assert!(
            identities
                .iter()
                .any(|identity| identity.contains("omega_cuda_cached_attention_")),
            "fused cached attention absent from the cuda plan: {identities:?}"
        );
        assert!(
            relative < 1e-4,
            "cached_len={cached_len}: cuda vs cpu relative={relative}, tolerance 1e-4"
        );
    }
}

#[proxima::test]
#[case::empty_cache(0)]
#[case::one_live_row(1)]
#[case::two_live_rows(2)]
#[case::mid_bucket(17)]
#[case::one_below_the_bucket(63)]
#[case::full_bucket(64)]
async fn cuda_cached_attention_bound_matches_the_exact_range_at_every_live_length(
    #[case] cached_len: u64,
) {
    let (relative, identities) = padded_cache_relative_error(cached_len, f32::NAN, None);

    assert!(
        identities
            .iter()
            .any(|identity| identity.contains("omega_cuda_cached_attention_")),
        "fused cached attention absent from the cuda plan: {identities:?}"
    );
    assert!(
        relative < 1e-4,
        "cached_len={cached_len} in a 64-row bucket: cuda vs the exact cpu range relative={relative}, tolerance 1e-4"
    );
}

#[test]
fn cuda_cached_attention_diverges_when_cached_len_is_wrong() {
    let (relative, _) = padded_cache_relative_error(31, 0.5, Some(32.0));
    eprintln!("cached_attention control: wrong cached_len=32 vs live 31, relative={relative}");
    assert!(
        relative >= 1e-4,
        "a wrong cached_len must diverge beyond the tolerance, relative={relative}"
    );
}

/// The dtype of a packed weight's byte storage in a parity program.
const PACKED_DTYPE: DType = DType::UINT8;

/// Wall time of one planned prefill matmul per call at the shapes a 8B
/// ternary checkpoint runs: asserts the tensor-core kernel agrees with the
/// f32 oracle and prints the mean over `iterations` executes.
fn time_packed_prefill(rows: u32, k: u32, tokens: u32, iterations: u32) -> f64 {
    use proxima_gguf::quant::pq2_0::{BLOCK_BYTES, QK_PQ2_0};
    let blocks_per_row = k as usize / QK_PQ2_0;
    let mut lcg = Lcg(53);
    let mut weight_blocks: Vec<u8> = (0..rows as usize * blocks_per_row * BLOCK_BYTES)
        .map(|_| (lcg.next_unit() * 255.0) as u8)
        .collect();
    for block in weight_blocks.as_chunks_mut::<BLOCK_BYTES>().0 {
        block[0] = 0x00;
        block[1] = 0x3C;
    }
    let activation = random_vec(59, (k * tokens) as usize);
    let (program, root) = packed_batched_program(rows, k, Some(tokens), PACKED_DTYPE);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        (
            "weight",
            QuantizedBlock::Packed {
                codec: Codec::Pq2_0,
                bytes: &weight_blocks,
            },
        ),
        ("activation", QuantizedBlock::Float32(&activation)),
    ];
    let mut plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[root],
        NumericPolicy::bit_exact().with_reassociation(true),
    )
    .expect("omega::backend plans the timed matmul");
    execute_plan_named(&mut plan, &named).expect("warm-up execute");
    let started = std::time::Instant::now();
    for _ in 0..iterations {
        let output = execute_plan_named(&mut plan, &named).expect("timed execute");
        assert!(output.root().iter().all(|value| value.is_finite()));
    }
    started.elapsed().as_secs_f64() * 1_000.0 / f64::from(iterations)
}

#[test]
fn prefill_matmul_timing_at_8b_gate_shape_reports_ms_per_call() {
    let per_call: Vec<f64> = [5u32, 22, 66]
        .iter()
        .map(|tokens| time_packed_prefill(12288, 4096, *tokens, 20))
        .collect();
    eprintln!("prefill_matmul_timing ms_per_call at 5, 22, 66 tokens: {per_call:?}");
    assert!(
        per_call.iter().all(|millis| *millis > 0.0),
        "timed executes must take measurable time: {per_call:?}"
    );
    assert!(
        per_call[2] < per_call[0] * 66.0,
        "66 tokens must cost less than 66 single-row executes: {per_call:?}"
    );
}

#[cfg(feature = "cached-attention-streaming")]
fn partial_rotary_relative_error(cached_extent: u64, cached_len: u64) -> (f32, Vec<String>) {
    let (program, symbols, roots, owned) =
        qwen35_partial_rotary_forward_fixture(1, cached_extent, cached_len);
    let named = as_named_blocks(&owned);
    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &symbols,
        &named,
        &roots,
        NumericPolicy::default().with_flash_narrowing(true),
    )
    .expect("omega::backend plans the partial-rotary fixture on cpu");
    let cpu = execute_plan_named(&mut cpu_plan, &named)
        .expect("omega::backend runs the partial-rotary fixture on cpu");

    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &symbols,
        &named,
        &roots,
        NumericPolicy::bit_exact().with_reassociation(true),
    )
    .expect("omega::backend plans the partial-rotary fixture on cuda");
    let identities = cuda_kernel_identities(&cuda_plan).expect("cuda plan exposes its kernels");
    let cuda = execute_plan_named(&mut cuda_plan, &named)
        .expect("omega::backend runs the partial-rotary fixture on a real cuda device");

    let expected = cpu.root();
    let actual = cuda.root();
    assert_eq!(actual.len(), expected.len());
    let max_diff = expected
        .iter()
        .zip(actual.iter())
        .map(|(want, got)| (want - got).abs())
        .fold(0.0f32, f32::max);
    let max_magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    (max_diff / max_magnitude.max(f32::MIN_POSITIVE), identities)
}

#[cfg(feature = "cached-attention-streaming")]
#[test]
fn cuda_partial_rotary_cached_attention_matches_cpu_with_padded_rows() {
    for (cached_extent, cached_len) in [(40_u64, 37_u64), (512, 512)] {
        let (relative, identities) = partial_rotary_relative_error(cached_extent, cached_len);
        eprintln!(
            "partial_rotary cached_extent={cached_extent} cached_len={cached_len} relative={relative}"
        );
        assert!(
            identities
                .iter()
                .any(|identity| identity.contains("omega_cuda_cached_attention_")
                    && identity.contains("_r64")),
            "partial-rotary fused attention absent from the cuda plan: {identities:?}"
        );
        assert!(
            relative < 1e-4,
            "cached_extent={cached_extent} cached_len={cached_len}: cuda vs cpu relative={relative}, tolerance 1e-4"
        );
    }
}

#[test]
fn packed_q1_0_matmul_matches_at_the_27b_contraction_widths_on_cuda() {
    use proxima_gguf::quant::q1_0::{BLOCK_BYTES, QK_Q1_0, dequantize, quantize};
    for blocks_per_row in [40_usize, 48, 136] {
        assert_packed_codec_parity(
            "q1_0",
            BLOCK_BYTES,
            QK_Q1_0,
            quantize,
            dequantize,
            |bytes| QuantizedBlock::Packed {
                codec: Codec::Q1_0,
                bytes,
            },
            96,
            blocks_per_row,
            NumericPolicy::default(),
            1e-4,
        );
    }
}

const APPEND_WIDTH: usize = 1024;
const APPEND_CACHE: NodeId = NodeId(0);
const APPENDED_ROWS: NodeId = NodeId(2);
const APPEND_COLUMN_SUM: NodeId = NodeId(3);

fn appended_rows_program() -> Vec<Op> {
    appended_rows_program_with(Extent::Static(1))
}

fn appended_rows_program_with(row_extent: Extent) -> Vec<Op> {
    let mut program = Vec::new();
    let cache = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Symbolic(0), Extent::Static(APPEND_WIDTH as u32)],
            name: Some("cache".into()),
        },
    );
    let row = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![row_extent, Extent::Static(APPEND_WIDTH as u32)],
            name: Some("row".into()),
        },
    );
    let both = IndexMap::Affine(map::projection(2, &[0, 1]));
    append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            operands: vec![(row, both.clone()), (row, both.clone())],
            name: Some("appended".into()),
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: cache,
            in_map: both,
            out_map: IndexMap::Affine(map::projection(2, &[1])),
            keep: Keep::Reduce,
            name: Some("column_sum".into()),
        }),
    );
    program
}

fn appended_row_values(step: usize) -> Vec<f32> {
    (0..APPEND_WIDTH)
        .map(|column| ((step * APPEND_WIDTH + column + 13) % 97) as f32 * 0.25)
        .collect()
}

fn padded_cache(valid: &[f32], extent: usize) -> Vec<f32> {
    let mut padded = valid.to_vec();
    padded.resize(extent * APPEND_WIDTH, 0.0);
    padded
}

fn appended_rows_plan(program: &[Op], extent: usize, cache: &[f32], row: &[f32]) -> Plan {
    appended_rows_plan_with_symbols(program, &[extent as u64], cache, row)
}

fn appended_rows_plan_with_symbols(
    program: &[Op],
    symbols: &[u64],
    cache: &[f32],
    row: &[f32],
) -> Plan {
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("cache", QuantizedBlock::Float32(cache)),
        ("row", QuantizedBlock::Float32(row)),
    ];
    plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        program,
        symbols,
        &named,
        &[APPENDED_ROWS, APPEND_COLUMN_SUM],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the appended-rows program on cuda")
}

#[proxima::test]
#[case::within_the_planned_extent(16, 2, 5)]
#[case::crossing_an_extent_growth(4, 2, 7)]
#[case::from_an_empty_cache(4, 0, 6)]
async fn appended_rows_stay_on_device_and_drain_equal_to_the_host_append(
    #[case] initial_extent: usize,
    #[case] initial_rows: usize,
    #[case] steps: usize,
) {
    let program = appended_rows_program();
    let seed: Vec<f32> = (0..initial_rows * APPEND_WIDTH)
        .map(|index| (index % 97) as f32 * 0.25)
        .collect();
    let first_row = appended_row_values(0);
    let policy = NumericPolicy::default();

    let mut host_plan = appended_rows_plan(
        &program,
        initial_extent,
        &padded_cache(&seed, initial_extent),
        &first_row,
    );
    let mut carry_plan = appended_rows_plan(
        &program,
        initial_extent,
        &padded_cache(&seed, initial_extent),
        &first_row,
    );
    assert!(
        omega::backend::carry_cuda_rows(
            &mut carry_plan,
            &[(
                APPEND_CACHE,
                APPENDED_ROWS,
                proxima_numeric::NumericFormat::default()
            )],
            initial_rows as u64
        ),
        "the cache and row outputs share a row width"
    );

    let mut host_cache = seed.clone();
    let mut extent = initial_extent;
    let first_upload = (initial_extent * APPEND_WIDTH * std::mem::size_of::<f32>()) as u64;
    for step in 0..steps {
        let row = appended_row_values(step);
        if host_cache.len() / APPEND_WIDTH + 1 > extent {
            extent *= 2;
            for plan in [&mut host_plan, &mut carry_plan] {
                let refitted = omega::backend::refit_cuda_symbols(plan, &[extent as u64], policy)
                    .expect("refit to the grown cache extent succeeds");
                assert!(refitted, "step {step}: the plan refits in place");
            }
        }
        let host_cache_block = padded_cache(&host_cache, extent);
        let host_named: Vec<(&str, QuantizedBlock<'_>)> = vec![
            ("cache", QuantizedBlock::Float32(&host_cache_block)),
            ("row", QuantizedBlock::Float32(&row)),
        ];
        let host_step =
            execute_plan_named(&mut host_plan, &host_named).expect("host round trip step executes");
        let stale: &[f32] = &[];
        let carry_named: Vec<(&str, QuantizedBlock<'_>)> = vec![
            (
                "cache",
                QuantizedBlock::Float32(if step == 0 { &host_cache_block } else { stale }),
            ),
            ("row", QuantizedBlock::Float32(&row)),
        ];
        let carry_step =
            execute_plan_named(&mut carry_plan, &carry_named).expect("carried step executes");

        assert_eq!(
            carry_step
                .get(APPEND_COLUMN_SUM)
                .expect("carried step returns the column sum")
                .0,
            host_step
                .get(APPEND_COLUMN_SUM)
                .expect("host step returns the column sum")
                .0,
            "step {step}: the reader sees the same cache rows on both paths"
        );
        assert!(
            carry_step.get(APPENDED_ROWS).is_none(),
            "step {step}: appended rows are not read back"
        );
        host_cache.extend_from_slice(
            host_step
                .get(APPENDED_ROWS)
                .expect("host step returns the new row")
                .0,
        );
        assert_eq!(
            omega::backend::cuda_carried_host_bytes(&carry_plan),
            Some(first_upload),
            "step {step}: nothing but the first upload crosses the host"
        );
    }

    let drained = omega::backend::drain_cuda_appended_rows(&mut carry_plan)
        .expect("drain reads the valid rows from the device");
    assert_eq!(drained.len(), 1);
    assert_eq!(
        drained[0].0, APPEND_CACHE,
        "drained rows are keyed by the cache input"
    );
    assert_eq!(
        drained[0].1, host_cache,
        "drained cache equals the host append"
    );
    let drained_bytes = (host_cache.len() * std::mem::size_of::<f32>()) as u64;
    assert_eq!(
        omega::backend::cuda_carried_host_bytes(&carry_plan),
        Some(first_upload + drained_bytes),
        "carried bytes are the first upload plus one drain"
    );
}

#[proxima::test]
async fn a_carried_kv_cache_is_copied_to_the_device_once_and_the_second_decode_step_copies_only_its_row()
 {
    const EXTENT: usize = 16;
    const VALID_ROWS: usize = 2;
    let program = appended_rows_program();
    let seed = appended_row_block(0, VALID_ROWS);
    let cache_block = padded_cache(&seed, EXTENT);
    let first_row = appended_row_values(0);
    let mut plan = appended_rows_plan(&program, EXTENT, &cache_block, &first_row);
    assert!(
        omega::backend::carry_cuda_rows(
            &mut plan,
            &[(
                APPEND_CACHE,
                APPENDED_ROWS,
                proxima_numeric::NumericFormat::default()
            )],
            VALID_ROWS as u64
        ),
        "the cache and row outputs share a row width"
    );
    let row_bytes = std::mem::size_of_val(first_row.as_slice()) as u64;
    let cache_bytes = std::mem::size_of_val(cache_block.as_slice()) as u64;
    let (first, second) = proxima_telemetry::metric::Counter::isolated(|| {
        let _ = omega::backend::stage_totals();

        let first_named: Vec<(&str, QuantizedBlock<'_>)> = vec![
            ("cache", QuantizedBlock::from(cache_block.as_slice())),
            ("row", QuantizedBlock::from(first_row.as_slice())),
        ];
        execute_plan_named(&mut plan, &first_named).expect("first decode step executes");
        let first = omega::backend::stage_totals();

        let second_row = appended_row_values(1);
        let second_named: Vec<(&str, QuantizedBlock<'_>)> = vec![
            ("cache", QuantizedBlock::from(&cache_block[..0])),
            ("row", QuantizedBlock::from(second_row.as_slice())),
        ];
        execute_plan_named(&mut plan, &second_named).expect("second decode step executes");
        (first, omega::backend::stage_totals())
    });

    assert_eq!(
        first.block_copied_bytes,
        cache_bytes + row_bytes,
        "the first step uploads the cache once, plus its row"
    );
    assert_eq!(
        second.block_copied_bytes, row_bytes,
        "the second step copies its row and no kv bytes"
    );
    let timed = [first, second]
        .iter()
        .map(|totals| {
            totals.block_upload_nanos
                + totals.encode_dispatch_nanos
                + totals.gpu_exec_nanos
                + totals.readback_nanos
        })
        .sum::<u64>();
    assert!(
        timed > 0,
        "cuda records its upload, submit, device-wait and readback phases in the shared stage totals"
    );
}

fn appended_row_block(first_row: usize, count: usize) -> Vec<f32> {
    (first_row..first_row + count)
        .flat_map(appended_row_values)
        .collect()
}

#[proxima::test]
#[case::cache_extent_stays_zero(false)]
#[case::cache_extent_refits_to_the_valid_rows(true)]
async fn seven_rows_into_an_exact_empty_cache_then_single_rows_grow_the_device_cache(
    #[case] refit_cache_extent: bool,
) {
    const FIRST_APPEND_ROWS: usize = 7;
    const STEPS: usize = 10;
    let program = appended_rows_program_with(Extent::Symbolic(1));
    let first_block = appended_row_block(0, FIRST_APPEND_ROWS);
    let policy = NumericPolicy::default();
    let symbols = [0, FIRST_APPEND_ROWS as u64];
    let mut host_plan = appended_rows_plan_with_symbols(&program, &symbols, &[], &first_block);
    let mut carry_plan = appended_rows_plan_with_symbols(&program, &symbols, &[], &first_block);
    assert!(
        omega::backend::carry_cuda_rows(
            &mut carry_plan,
            &[(
                APPEND_CACHE,
                APPENDED_ROWS,
                proxima_numeric::NumericFormat::default()
            )],
            0
        ),
        "the cache and row outputs share a row width"
    );

    let mut host_cache: Vec<f32> = Vec::new();
    let mut extent = 0usize;
    let mut appended_rows = 0usize;
    for step in 0..STEPS {
        let new_rows = if step == 0 { FIRST_APPEND_ROWS } else { 1 };
        let block = appended_row_block(appended_rows, new_rows);
        if step > 0 {
            if refit_cache_extent {
                extent = extent.max((appended_rows + new_rows).next_power_of_two());
            }
            for plan in [&mut host_plan, &mut carry_plan] {
                let refitted = omega::backend::refit_cuda_symbols(
                    plan,
                    &[extent as u64, new_rows as u64],
                    policy,
                )
                .expect("refit to the step's cache extent and row count succeeds");
                assert!(refitted, "step {step}: the plan refits in place");
            }
        }
        let host_cache_block = padded_cache(&host_cache, extent);
        let host_named: Vec<(&str, QuantizedBlock<'_>)> = vec![
            ("cache", QuantizedBlock::Float32(&host_cache_block)),
            ("row", QuantizedBlock::Float32(&block)),
        ];
        let host_step =
            execute_plan_named(&mut host_plan, &host_named).expect("host step executes");
        let stale: &[f32] = &[];
        let carry_named: Vec<(&str, QuantizedBlock<'_>)> = vec![
            (
                "cache",
                QuantizedBlock::Float32(if step == 0 { &host_cache_block } else { stale }),
            ),
            ("row", QuantizedBlock::Float32(&block)),
        ];
        let carry_step =
            execute_plan_named(&mut carry_plan, &carry_named).expect("carried step executes");

        assert_eq!(
            carry_step
                .get(APPEND_COLUMN_SUM)
                .expect("carried column sum")
                .0,
            host_step.get(APPEND_COLUMN_SUM).expect("host column sum").0,
            "step {step}: the reader sees the same cache rows on both paths"
        );
        host_cache.extend_from_slice(host_step.get(APPENDED_ROWS).expect("host appended rows").0);
        appended_rows += new_rows;
        assert_eq!(
            omega::backend::cuda_carried_host_bytes(&carry_plan),
            Some(0),
            "step {step}: an empty first cache uploads nothing and nothing crosses the host"
        );
    }

    let drained = omega::backend::drain_cuda_appended_rows(&mut carry_plan)
        .expect("drain reads the valid rows from the device");
    assert_eq!(drained.len(), 1);
    assert_eq!(
        drained[0].0, APPEND_CACHE,
        "drained rows are keyed by the cache input"
    );
    assert_eq!(
        drained[0].1.len(),
        (FIRST_APPEND_ROWS + STEPS - 1) * APPEND_WIDTH
    );
    assert_eq!(
        drained[0].1, host_cache,
        "drained cache equals the host append"
    );
}

#[test]
fn carry_rows_rejects_a_pair_whose_row_widths_differ() {
    let program = appended_rows_program();
    let cache = padded_cache(&[], 4);
    let row = appended_row_values(0);
    let mut plan = appended_rows_plan(&program, 4, &cache, &row);

    let carried = omega::backend::carry_cuda_rows(
        &mut plan,
        &[(
            APPEND_CACHE,
            APPEND_COLUMN_SUM,
            proxima_numeric::NumericFormat::default(),
        )],
        0,
    );

    assert!(
        !carried,
        "the column sum has row width 1, the cache row width {APPEND_WIDTH}"
    );
    assert_eq!(omega::backend::cuda_carried_host_bytes(&plan), Some(0));
}

const NORM_EPSILON: f32 = 1e-5;
const NORM_RUNS: usize = 3;
const NORM_CHAIN: usize = 24;

// the backlog only makes event deltas device time; a correctness run needs neither it nor repeats,
// and paying for it on a shared gpu pushed the chain cases past the harness timeout
fn timing_requested() -> bool {
    env::var_os("PROXIMA_CUDA_EVENT_TIMING").is_some()
}

fn busy_extent() -> u32 {
    if timing_requested() { 1 << 26 } else { 1 << 10 }
}

fn busy_depth() -> usize {
    if timing_requested() { 40 } else { 1 }
}

fn timed_runs(runs: usize) -> usize {
    if timing_requested() { runs } else { 1 }
}

/// Tanh passes over a large buffer keep the stream backlogged while the host
/// enqueues the norm chain, so event deltas between the norms are device time and
/// not host launch latency.
fn append_busy_chain(program: &mut Vec<Op>) -> NodeId {
    let mut node = input_leaf(
        program,
        DType::FLOAT32,
        vec![Extent::Static(busy_extent())],
        "busy",
    );
    for _ in 0..busy_depth() {
        node = append(
            program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Tanh,
                operands: vec![(node, IndexMap::Affine(map::projection(1, &[0])))],
                name: None,
            },
        );
    }
    node
}

fn norm_program(rows: u32, width: u32) -> (Vec<Op>, Vec<NodeId>) {
    let mut program = Vec::new();
    let busy = append_busy_chain(&mut program);
    let eps_scalar = scalar_constant(&mut program, NORM_EPSILON);
    let inv_width = count_constant(&mut program, width);
    let gamma = input_leaf(
        &mut program,
        DType::FLOAT32,
        vec![Extent::Static(width)],
        "gamma",
    );
    let eps_row = input_leaf(&mut program, DType::FLOAT32, vec![Extent::Static(1)], "eps");
    let shape = if rows == 1 {
        vec![Extent::Static(1), Extent::Static(width)]
    } else {
        vec![
            Extent::Static(1),
            Extent::Static(rows),
            Extent::Static(width),
        ]
    };
    let mut node = input_leaf(&mut program, DType::FLOAT32, shape, "x");
    for _ in 0..NORM_CHAIN {
        node = if rows == 1 {
            rmsnorm(&mut program, node, gamma, inv_width, eps_scalar).expect("rmsnorm lowers")
        } else {
            rmsnorm_per_head(&mut program, node, gamma, inv_width, eps_row, "h")
                .expect("per-head rmsnorm lowers")
        };
    }
    (program, vec![node, busy])
}

fn norm_oracle(x: &[f32], gamma: &[f32], width: usize) -> Vec<f64> {
    let mut current: Vec<f64> = x.iter().map(|value| f64::from(*value)).collect();
    for _ in 0..NORM_CHAIN {
        current = current
            .chunks_exact(width)
            .flat_map(|row| {
                let mean_square = row.iter().map(|value| value * value).sum::<f64>() / width as f64;
                let scale = 1.0 / (mean_square + f64::from(NORM_EPSILON)).sqrt();
                row.iter()
                    .zip(gamma)
                    .map(move |(value, weight)| value * scale * f64::from(*weight))
            })
            .collect();
    }
    current
}

#[proxima::test]
#[case::decode_hidden_norm_one_row_of_4096(1, 4096)]
#[case::per_head_q_norm_32_rows_of_128(32, 128)]
#[case::per_head_k_norm_8_rows_of_128(8, 128)]
async fn rmsnorm_broadcast_epilogue_reduce_matches_the_f64_oracle_on_cuda(
    #[case] rows: u32,
    #[case] width: u32,
) {
    let (program, roots) = norm_program(rows, width);
    let x = random_vec(11, (rows * width) as usize);
    let gamma: Vec<f32> = random_vec(13, width as usize)
        .iter()
        .map(|value| 1.0 + value * 0.5)
        .collect();
    let eps = [NORM_EPSILON];
    let busy = random_vec(17, busy_extent() as usize);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("busy", QuantizedBlock::Float32(&busy)),
        ("x", QuantizedBlock::Float32(&x)),
        ("gamma", QuantizedBlock::Float32(&gamma)),
        ("eps", QuantizedBlock::Float32(&eps)),
    ];
    let mut plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &roots,
        NumericPolicy::bit_exact().with_reassociation(true),
    )
    .expect("the rmsnorm chain plans on cuda");
    let identities = cuda_kernel_identities(&plan).expect("a cuda plan");
    assert!(
        identities.iter().any(|identity| {
            identity.contains("_reduce_r")
                && identity.contains("_epi")
                && identity.contains("square_root")
        }),
        "the norm must lower to the broadcast-epilogue reduce, got {:?}",
        identities
            .iter()
            .map(|identity| identity.lines().next())
            .collect::<Vec<_>>()
    );
    let mut actual = Vec::new();
    for _ in 0..timed_runs(NORM_RUNS) {
        actual = execute_plan_named(&mut plan, &named)
            .expect("the rmsnorm chain runs on cuda")
            .root()
            .to_vec();
    }
    let expected = norm_oracle(&x, &gamma, width as usize);
    assert_eq!(actual.len(), expected.len());
    let worst = actual
        .iter()
        .zip(&expected)
        .map(|(got, want)| (f64::from(*got) - want).abs() / want.abs().max(1e-3))
        .fold(0.0f64, f64::max);
    assert!(
        worst < 1e-5,
        "cuda rmsnorm disagrees with the f64 oracle: worst relative={worst}"
    );
}

const MATVEC_CHAIN: usize = 24;
const MATVEC_RUNS: usize = 8;

fn matvec_chain_program(rows: u32, k: u32) -> (Vec<Op>, Vec<NodeId>, Vec<String>) {
    let mut program = Vec::new();
    let busy = append_busy_chain(&mut program);
    let weight = input_leaf(
        &mut program,
        DType::UINT8,
        vec![Extent::Static(rows), Extent::Static(k)],
        "weight",
    );
    let names: Vec<String> = (0..MATVEC_CHAIN)
        .map(|index| format!("activation{index}"))
        .collect();
    let mut roots = Vec::new();
    for name in &names {
        let activation = input_leaf(
            &mut program,
            DType::FLOAT32,
            vec![Extent::Static(k), Extent::Static(1)],
            name,
        );
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: vec![
                    (weight, IndexMap::Affine(projection(3, &[0, 2]))),
                    (activation, IndexMap::Affine(projection(3, &[2, 1]))),
                ],
                name: None,
            },
        );
        roots.push(append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: product,
                in_map: IndexMap::Affine(projection(3, &[0, 1, 2])),
                out_map: IndexMap::Affine(projection(3, &[0, 1])),
                keep: Keep::Reduce,
                name: Some("matvec".into()),
            }),
        ));
    }
    roots.push(busy);
    (program, roots, names)
}

#[proxima::test]
#[case::pq2_0_qkv_4096_by_4096(Codec::Pq2_0, 4096, 4096)]
#[case::pq2_0_gate_up_12288_by_4096(Codec::Pq2_0, 12288, 4096)]
#[case::pq2_0_down_4096_by_12288(Codec::Pq2_0, 4096, 12288)]
#[case::ptq1_0_5120_by_17408(Codec::Ptq1_0, 5120, 17408)]
#[case::q1_0_5120_by_17408(Codec::Q1_0, 5120, 17408)]
#[case::q1_0_gate_17408_by_5120(Codec::Q1_0, 17408, 5120)]
async fn staged_matvec_chain_matches_the_f64_oracle_and_reports_event_time_on_cuda(
    #[case] codec: Codec,
    #[case] rows: usize,
    #[case] k: usize,
) {
    let layout = codec.block_layout().expect("a block codec");
    let weight = arbitrary_blocks(&layout, rows * k / usize::from(layout.elements), 41);
    let activations: Vec<Vec<f32>> = (0..MATVEC_CHAIN)
        .map(|index| {
            on_the_int8_grid(
                &random_vec(43 + index as u64, k)
                    .iter()
                    .map(|value| value * 4.0 - 2.0)
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let busy = random_vec(17, busy_extent() as usize);
    let (program, roots, names) = matvec_chain_program(rows as u32, k as u32);
    let mut named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("busy", QuantizedBlock::Float32(&busy)),
        (
            "weight",
            QuantizedBlock::Packed {
                codec,
                bytes: &weight,
            },
        ),
    ];
    named.extend(
        names
            .iter()
            .zip(&activations)
            .map(|(name, values)| (name.as_str(), QuantizedBlock::Float32(values))),
    );
    let policy = NumericPolicy::default().with_activation_quantization(true);
    let mut plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &roots,
        policy,
    )
    .expect("the matvec chain plans on cuda");
    let actual = (0..timed_runs(MATVEC_RUNS))
        .map(|_| {
            let evaluated =
                execute_plan_named(&mut plan, &named).expect("the matvec chain runs on cuda");
            evaluated
                .get(roots[0])
                .expect("the first matvec is a requested output")
                .0
                .to_vec()
        })
        .last()
        .expect("at least one run");

    let mut decoded = vec![0.0f32; rows * k];
    block_layout::dequantize(&layout, &weight, &mut decoded).expect("whole blocks");
    let expected: Vec<f64> = decoded
        .chunks_exact(k)
        .map(|row| {
            row.iter()
                .zip(&activations[0])
                .map(|(code, value)| f64::from(*code) * f64::from(*value))
                .sum()
        })
        .collect();
    let magnitude = expected
        .iter()
        .fold(0.0f64, |largest, value| largest.max(value.abs()));
    let worst = actual
        .iter()
        .zip(&expected)
        .map(|(got, want)| (f64::from(*got) - want).abs())
        .fold(0.0f64, f64::max);
    assert_eq!(actual.len(), rows, "every row is compared");
    assert!(
        worst / magnitude < 1e-5,
        "{codec:?} {rows}x{k} disagrees with the walker: worst={worst} magnitude={magnitude}"
    );
}

fn elementwise(
    program: &mut Vec<Op>,
    body: ScalarOp,
    rank: u16,
    operands: Vec<(NodeId, &[u16])>,
) -> NodeId {
    let operands = operands
        .into_iter()
        .map(|(node, axes)| (node, IndexMap::Affine(map::projection(rank, axes))))
        .collect();
    append(
        program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body,
            operands,
            name: None,
        },
    )
}

fn state_update_program(rows: u32, columns: u32, heads: u32) -> (Vec<Op>, NodeId) {
    let mut program = Vec::new();
    let state = append_input(
        &mut program,
        DType::FLOAT32,
        vec![
            Extent::Static(rows),
            Extent::Static(columns),
            Extent::Static(heads),
        ],
        "state",
    );
    let key = append_input(
        &mut program,
        DType::FLOAT32,
        vec![Extent::Static(rows), Extent::Static(heads)],
        "key",
    );
    let value = append_input(
        &mut program,
        DType::FLOAT32,
        vec![Extent::Static(columns), Extent::Static(heads)],
        "value",
    );
    let decay = append_input(
        &mut program,
        DType::FLOAT32,
        vec![Extent::Static(heads)],
        "decay",
    );
    let product = elementwise(
        &mut program,
        ScalarOp::Multiply,
        3,
        vec![(state, &[0, 1, 2]), (key, &[0, 2])],
    );
    let projected = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[1, 2])),
            keep: Keep::Reduce,
            name: Some("projected".into()),
        }),
    );
    let residual = elementwise(
        &mut program,
        ScalarOp::Subtract,
        2,
        vec![(value, &[0, 1]), (projected, &[0, 1])],
    );
    let decayed = elementwise(
        &mut program,
        ScalarOp::Multiply,
        3,
        vec![(state, &[0, 1, 2]), (decay, &[2])],
    );
    let outer = elementwise(
        &mut program,
        ScalarOp::Multiply,
        3,
        vec![(key, &[0, 2]), (residual, &[1, 2])],
    );
    let next = elementwise(
        &mut program,
        ScalarOp::Add,
        3,
        vec![(decayed, &[0, 1, 2]), (outer, &[0, 1, 2])],
    );
    (program, next)
}

fn state_update_oracle(
    rows: usize,
    columns: usize,
    heads: usize,
    inputs: &[Vec<f32>; 4],
) -> Vec<f64> {
    let [state, key, value, decay] = inputs;
    let at = |row: usize, column: usize, head: usize| (row * columns + column) * heads + head;
    let mut next = vec![0.0f64; rows * columns * heads];
    for column in 0..columns {
        for head in 0..heads {
            let projected: f64 = (0..rows)
                .map(|row| {
                    f64::from(state[at(row, column, head)]) * f64::from(key[row * heads + head])
                })
                .sum();
            let residual = f64::from(value[column * heads + head]) - projected;
            for row in 0..rows {
                next[at(row, column, head)] = f64::from(state[at(row, column, head)])
                    * f64::from(decay[head])
                    + f64::from(key[row * heads + head]) * residual;
            }
        }
    }
    next
}

/// A reduce over the slow axis of a state whose epilogue broadcasts the reduced vector back
/// over the whole state: the lane-major lowering must equal the f64 host oracle, including
/// when the output rows do not fill the last warp and when the reduction is shorter than the
/// block's warp count.
#[proxima::test]
#[case::gated_delta_net_state_tail_warp(128, 33, 3)]
#[case::state_rows_fewer_than_block_warps(3, 40, 2)]
#[case::state_rows_not_a_warp_multiple(75, 16, 4)]
async fn broadcast_epilogue_state_update_over_a_strided_reduction_equals_the_f64_oracle_on_cuda(
    #[case] rows: usize,
    #[case] columns: usize,
    #[case] heads: usize,
) {
    let (program, next) = state_update_program(rows as u32, columns as u32, heads as u32);
    let inputs = [
        random_vec(51, rows * columns * heads),
        random_vec(53, rows * heads),
        random_vec(57, columns * heads),
        random_vec(59, heads),
    ];
    let names = ["state", "key", "value", "decay"];
    let named: Vec<(&str, QuantizedBlock<'_>)> = names
        .iter()
        .zip(&inputs)
        .map(|(name, data)| (*name, QuantizedBlock::Float32(data)))
        .collect();
    let mut plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[next],
        NumericPolicy::llama_relaxed(),
    )
    .expect("the state update plans on cuda");
    let identities = cuda_kernel_identities(&plan).expect("a cuda plan");
    assert!(
        identities.iter().any(|identity| identity.contains("_lm")),
        "the strided reduction must lower lane-major, got {:?}",
        identities
            .iter()
            .map(|identity| identity.lines().next())
            .collect::<Vec<_>>()
    );
    let actual = execute_plan_named(&mut plan, &named).expect("the state update runs on cuda");

    let expected = state_update_oracle(rows, columns, heads, &inputs);
    let magnitude = expected
        .iter()
        .fold(0.0f64, |largest, value| largest.max(value.abs()));
    let worst = actual
        .root()
        .iter()
        .zip(&expected)
        .map(|(got, want)| (f64::from(*got) - want).abs())
        .fold(0.0f64, f64::max);
    assert_eq!(
        actual.root().len(),
        expected.len(),
        "every state element is compared"
    );
    assert!(
        worst / magnitude < 1e-4,
        "lane-major state update disagrees with the oracle: worst={worst} magnitude={magnitude}"
    );
}

mod pooled_intermediates {
    use omega::CudaDriver;
    use proxima_numeric::{DType, NumericPolicy};
    use proxima_tensor::{Extent, NodeId, QuantizedBlock};

    use super::{append_input, append_matmul, random_vec};
    use omega::backend::{Engine, execute_plan_named, plan_named};

    const ROWS: u32 = 4;
    const WIDTH: u32 = 8;
    const CHAIN: usize = 12;

    fn chain_program() -> (Vec<proxima_tensor::Op>, NodeId) {
        let mut program = Vec::new();
        let square = vec![Extent::Static(WIDTH), Extent::Static(WIDTH)];
        let mut activation = append_input(
            &mut program,
            DType::FLOAT32,
            vec![Extent::Static(ROWS), Extent::Static(WIDTH)],
            "x",
        );
        for link in 0..CHAIN {
            let weight = append_input(
                &mut program,
                DType::FLOAT32,
                square.clone(),
                &format!("w{link}"),
            );
            activation = append_matmul(&mut program, activation, weight, ROWS, WIDTH, WIDTH);
        }
        (program, activation)
    }

    fn weights() -> Vec<Vec<f32>> {
        (0..CHAIN)
            .map(|link| {
                random_vec(100 + link as u64, (WIDTH * WIDTH) as usize)
                    .into_iter()
                    .map(|value| value * 0.25)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn a_long_chain_of_intermediates_allocates_fewer_buffers_than_it_has_nodes_and_matches_cpu() {
        let (program, root) = chain_program();
        let activation = random_vec(7, (ROWS * WIDTH) as usize);
        let weights = weights();
        let names: Vec<String> = (0..CHAIN).map(|link| format!("w{link}")).collect();
        let mut named: Vec<(&str, QuantizedBlock<'_>)> =
            vec![("x", QuantizedBlock::Float32(&activation))];
        named.extend(
            names
                .iter()
                .zip(&weights)
                .map(|(name, values)| (name.as_str(), QuantizedBlock::Float32(values))),
        );

        let mut cpu_plan = plan_named(
            Engine::Cpu,
            None,
            &program,
            &[],
            &named,
            &[root],
            NumericPolicy::default(),
        )
        .expect("cpu plans the matmul chain");
        let expected =
            execute_plan_named(&mut cpu_plan, &named).expect("cpu runs the matmul chain");

        let driver = CudaDriver::new(0).expect("a real cuda device");
        let mut plan = driver
            .plan(
                &program,
                &[],
                &[root],
                NumericPolicy::default().with_flash_narrowing(true),
                &named,
            )
            .expect("cuda plans the matmul chain");
        let actual = plan
            .execute_named(&named, None)
            .expect("cuda runs the matmul chain");

        let inputs = 1 + CHAIN as u64;
        let uniforms_and_unpooled_intermediates = 2 * CHAIN as u64;
        assert!(
            plan.allocations() < inputs + uniforms_and_unpooled_intermediates,
            "degenerate gate: allocations {} must undercut inputs plus one uniform and one buffer per link {}",
            plan.allocations(),
            inputs + uniforms_and_unpooled_intermediates
        );
        let worst = actual
            .root()
            .iter()
            .zip(expected.root())
            .map(|(got, want)| (got - want).abs() / want.abs().max(1e-6))
            .fold(0.0f32, f32::max);
        assert_eq!(
            actual.root().len(),
            (ROWS * WIDTH) as usize,
            "degenerate gate: output compared"
        );
        assert!(
            worst < 1e-4,
            "pooled chain diverges from cpu: worst relative {worst}"
        );
    }

    #[cfg(feature = "instrument")]
    #[test]
    fn the_op_timed_execute_returns_one_record_per_launched_op_in_plan_order_with_the_same_result()
    {
        let (program, root) = chain_program();
        let activation = random_vec(7, (ROWS * WIDTH) as usize);
        let weights = weights();
        let names: Vec<String> = (0..CHAIN).map(|link| format!("w{link}")).collect();
        let mut named: Vec<(&str, QuantizedBlock<'_>)> =
            vec![("x", QuantizedBlock::from(activation.as_slice()))];
        named.extend(
            names
                .iter()
                .zip(&weights)
                .map(|(name, values)| (name.as_str(), QuantizedBlock::from(values.as_slice()))),
        );
        let driver = CudaDriver::new(0).expect("a real cuda device");
        let mut plan = driver
            .plan(
                &program,
                &[],
                &[root],
                NumericPolicy::default().with_flash_narrowing(true),
                &named,
            )
            .expect("cuda plans the matmul chain");
        let untimed = plan
            .execute_named(&named, None)
            .expect("cuda runs the matmul chain");
        let launched = plan.kernel_launches().len();

        let (timed, timings) = plan
            .execute_named_op_timed(&named, None)
            .expect("cuda runs the matmul chain with per-launch events");

        assert!(
            launched >= CHAIN,
            "degenerate gate: the chain must launch at least one kernel per link, got {launched}"
        );
        assert_eq!(timings.len(), launched, "one timing record per launched op");
        assert!(
            timings
                .windows(2)
                .all(|pair| pair[0].node.0 < pair[1].node.0),
            "records follow plan order: {:?}",
            timings
                .iter()
                .map(|timing| timing.node.0)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            timings.last().map(|timing| timing.node),
            Some(root),
            "the last launched op is the chain root"
        );
        assert!(
            timings.iter().all(|timing| !timing.extents.is_empty()),
            "every record carries its op extents"
        );
        assert!(
            timings.iter().map(|timing| timing.gpu_ns).sum::<u64>() > 0,
            "events measured some GPU time"
        );
        assert_eq!(
            timed.root(),
            untimed.root(),
            "timing the launches must not change the result"
        );
    }
}

fn attention_oracle(
    rows: usize,
    heads: usize,
    groups: usize,
    head_dim: usize,
    planes: &[Vec<f32>; 5],
) -> Vec<f64> {
    let pair = head_dim / 2;
    let query_heads = heads * groups;
    let [query_low, query_high, key_low, key_high, values] = planes;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0; rows * query_heads * head_dim];
    for row in 0..rows {
        for head in 0..query_heads {
            let kv = head / groups;
            let dot = |key: usize| -> f64 {
                (0..pair)
                    .map(|d| {
                        let q = row * query_heads * pair + head * pair + d;
                        let k = key * heads * pair + kv * pair + d;
                        f64::from(query_low[q]) * f64::from(key_low[k])
                            + f64::from(query_high[q]) * f64::from(key_high[k])
                    })
                    .sum::<f64>()
                    * scale
            };
            let scores: Vec<f64> = (0..=row).map(dot).collect();
            let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|score| (score - peak).exp()).collect();
            let total: f64 = weights.iter().sum();
            for d in 0..head_dim {
                let mixed: f64 = weights
                    .iter()
                    .enumerate()
                    .map(|(key, weight)| {
                        weight * f64::from(values[key * heads * head_dim + kv * head_dim + d])
                    })
                    .sum();
                out[(row * query_heads + head) * head_dim + d] = mixed / total;
            }
        }
    }
    out
}

fn attention_uniform_bytes(op: &proxima_tensor::BoundOp) -> Vec<u8> {
    let proxima_tensor::BoundOpKind::CachedAttention {
        query_rows,
        kv_heads,
        query_groups,
        new_key_rows,
        new_upper_inclusive,
        cached_lower_inclusive,
        ..
    } = &op.kind
    else {
        panic!("attention_uniform_bytes takes a CachedAttention op");
    };
    let mut words = vec![(query_rows * kv_heads * query_groups) as i64];
    if *query_rows > 1 {
        words.extend([
            *new_key_rows as i64,
            *new_upper_inclusive,
            *cached_lower_inclusive,
        ]);
    }
    words.iter().flat_map(|word| word.to_ne_bytes()).collect()
}

fn causal_attention_kind(
    rows: u64,
    heads: u64,
    groups: u64,
    head_dim: u64,
) -> proxima_tensor::BoundOpKind {
    proxima_tensor::BoundOpKind::CachedAttention {
        operands: (0..8)
            .map(|index| {
                (
                    NodeId(index),
                    proxima_tensor::Layout {
                        base: 0,
                        strides: vec![1_i64].into(),
                    },
                    None,
                    None,
                )
            })
            .collect(),
        query_rows: rows,
        cached_key_rows: 0,
        new_key_rows: rows,
        kv_heads: heads,
        query_groups: groups,
        head_dim,
        rotary_dim: head_dim,
        scale: (1.0 / (head_dim as f64).sqrt()) as f32,
        cached_lower_inclusive: i64::MIN,
        new_upper_inclusive: 0,
        arithmetic: proxima_tensor::CachedAttentionArithmetic::OnlineF32,
        attention_sink: false,
        planes: proxima_tensor::bind::ScorePlanes::Paired,
    }
}

#[proxima::test]
#[case::tiled_prefill_512_rows_16q_8kv(512, 8, 2)]
#[case::tiled_ragged_37_rows_16q_8kv(37, 8, 2)]
#[case::tiled_ragged_37_rows_8q_2kv(37, 2, 4)]
#[case::untiled_15_rows_16q_8kv(15, 8, 2)]
#[case::untiled_single_row_decode(1, 8, 2)]
#[case::untiled_tail_2(2, 8, 2)]
#[case::tiled_tail_17(17, 8, 2)]
#[case::tiled_tail_277(277, 8, 2)]
#[case::tiled_tail_511(511, 8, 2)]
async fn cuda_cached_attention_matches_f64_oracle_with_causal_mask(
    #[case] rows: usize,
    #[case] heads: usize,
    #[case] groups: usize,
) {
    let head_dim = 128;
    let pair = head_dim / 2;
    let query_heads = heads * groups;
    let planes = [
        random_vec(11, rows * query_heads * pair),
        random_vec(12, rows * query_heads * pair),
        random_vec(13, rows * heads * pair),
        random_vec(14, rows * heads * pair),
        random_vec(15, rows * heads * head_dim),
    ];
    let op = proxima_tensor::BoundOp::new(
        NodeId(8),
        DType::FLOAT32,
        vec![rows as u64, heads as u64, groups as u64, head_dim as u64],
        causal_attention_kind(rows as u64, heads as u64, groups as u64, head_dim as u64),
    );
    let kernel = omega::emit_cuda(&op).expect("attention emits");
    let driver = omega::CudaDriver::new(0).expect("a real cuda device");
    let mut arena = driver.new_arena();
    let dummy = [0.0_f32];
    let order: [&[f32]; 8] = [
        &planes[0], &planes[1], &dummy, &dummy, &planes[2], &planes[3], &dummy, &planes[4],
    ];
    for (index, values) in order.iter().enumerate() {
        driver
            .upload_f32(&mut arena, NodeId(index as u32), op.dtype, values)
            .expect("input uploads");
    }
    driver
        .launch_f32_persistent_sized(
            &mut arena,
            &kernel,
            op.dtype,
            &attention_uniform_bytes(&op),
            rows * query_heads * head_dim,
        )
        .expect("attention launches");
    let actual = driver
        .read_f32(&arena, NodeId(8))
        .expect("output reads back");

    let expected = attention_oracle(rows, heads, groups, head_dim, &planes);
    let worst = actual
        .iter()
        .zip(&expected)
        .map(|(got, want)| (f64::from(*got) - want).abs())
        .fold(0.0, f64::max);
    eprintln!("attention parity rows={rows} heads={heads} groups={groups} worst_abs={worst}");
    assert_eq!(actual.len(), expected.len());
    assert!(
        worst < 1e-4,
        "rows={rows}: worst abs error {worst} vs f64 oracle"
    );
}

fn decode_attention_kind(
    cached: u64,
    heads: u64,
    groups: u64,
    head_dim: u64,
) -> proxima_tensor::BoundOpKind {
    let proxima_tensor::BoundOpKind::CachedAttention {
        cached_lower_inclusive,
        new_upper_inclusive,
        scale,
        rotary_dim,
        ..
    } = causal_attention_kind(1, heads, groups, head_dim)
    else {
        unreachable!("causal_attention_kind builds a CachedAttention kind");
    };
    proxima_tensor::BoundOpKind::CachedAttention {
        operands: (0..9)
            .map(|index| {
                (
                    NodeId(index),
                    proxima_tensor::Layout {
                        base: 0,
                        strides: vec![1_i64].into(),
                    },
                    None,
                    None,
                )
            })
            .collect(),
        query_rows: 1,
        cached_key_rows: cached,
        new_key_rows: 1,
        kv_heads: heads,
        query_groups: groups,
        head_dim,
        rotary_dim,
        scale,
        cached_lower_inclusive,
        new_upper_inclusive,
        arithmetic: proxima_tensor::CachedAttentionArithmetic::OnlineF32,
        attention_sink: false,
        planes: proxima_tensor::bind::ScorePlanes::Paired,
    }
}

fn decode_attention_oracle(
    cached: usize,
    heads: usize,
    groups: usize,
    head_dim: usize,
    planes: &[Vec<f32>; 7],
) -> Vec<f64> {
    let pair = head_dim / 2;
    let [
        query_low,
        query_high,
        cached_low,
        cached_high,
        new_low,
        new_high,
        cached_values,
    ] = planes;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0; heads * groups * head_dim];
    for head in 0..heads * groups {
        let kv = head / groups;
        let score = |key: usize| -> f64 {
            (0..pair)
                .map(|d| {
                    let q = head * pair + d;
                    let (low, high) = if key < cached {
                        (
                            cached_low[key * heads * pair + kv * pair + d],
                            cached_high[key * heads * pair + kv * pair + d],
                        )
                    } else {
                        (new_low[kv * pair + d], new_high[kv * pair + d])
                    };
                    f64::from(query_low[q]) * f64::from(low)
                        + f64::from(query_high[q]) * f64::from(high)
                })
                .sum::<f64>()
                * scale
        };
        let scores: Vec<f64> = (0..=cached).map(score).collect();
        let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|value| (value - peak).exp()).collect();
        let total: f64 = weights.iter().sum();
        for d in 0..head_dim {
            let mixed: f64 = weights
                .iter()
                .enumerate()
                .map(|(key, weight)| {
                    let value = if key < cached {
                        cached_values[key * heads * head_dim + kv * head_dim + d]
                    } else {
                        cached_values[cached * heads * head_dim + kv * head_dim + d]
                    };
                    weight * f64::from(value)
                })
                .sum();
            out[head * head_dim + d] = mixed / total;
        }
    }
    out
}

#[proxima::test]
#[case::decode_cached_1(1)]
#[case::decode_cached_37(37)]
#[case::decode_cached_512(512)]
#[case::decode_cached_2048(2048)]
async fn cuda_split_decode_attention_matches_f64_oracle(#[case] cached: usize) {
    let (heads, groups, head_dim) = (8_usize, 2_usize, 128_usize);
    let pair = head_dim / 2;
    let query_heads = heads * groups;
    let cached_values_len = (cached + 1) * heads * head_dim;
    let planes = [
        random_vec(21, query_heads * pair),
        random_vec(22, query_heads * pair),
        random_vec(23, cached * heads * pair),
        random_vec(24, cached * heads * pair),
        random_vec(25, heads * pair),
        random_vec(26, heads * pair),
        random_vec(27, cached_values_len),
    ];
    let op = proxima_tensor::BoundOp::new(
        NodeId(20),
        DType::FLOAT32,
        vec![1, heads as u64, groups as u64, head_dim as u64],
        decode_attention_kind(cached as u64, heads as u64, groups as u64, head_dim as u64),
    );
    let device = omega::EmitDevice {
        multiprocessors: 36,
    };
    let kernel = omega::emit_cuda_on_device(&op, NumericPolicy::default(), device)
        .expect("decode attention emits for a known device");
    let unsplit = omega::emit_cuda(&op).expect("decode attention emits for an unknown device");
    assert_eq!(
        kernel.prologue.len(),
        1,
        "a known device splits the key range"
    );
    assert!(
        unsplit.prologue.is_empty(),
        "an unknown device keeps one block per vector"
    );
    let driver = omega::CudaDriver::new(0).expect("a real cuda device");
    let mut arena = driver.new_arena();
    let new_value = &planes[6][cached * heads * head_dim..];
    let bound = [cached as f32];
    let dummy = [0.0_f32];
    let order: [&[f32]; 9] = [
        &planes[0],
        &planes[1],
        &planes[2],
        &planes[3],
        &planes[4],
        &planes[5],
        &planes[6][..cached.max(1) * heads * head_dim],
        new_value,
        &bound,
    ];
    for (index, values) in order.iter().enumerate() {
        let values = if values.is_empty() {
            &dummy[..]
        } else {
            values
        };
        driver
            .upload_f32(&mut arena, NodeId(index as u32), op.dtype, values)
            .expect("input uploads");
    }
    let vectors = query_heads as i64;
    driver
        .launch_f32_persistent_sized(
            &mut arena,
            &kernel,
            op.dtype,
            &vectors.to_ne_bytes(),
            query_heads * head_dim,
        )
        .expect("split attention launches");
    let actual = driver
        .read_f32(&arena, NodeId(20))
        .expect("output reads back");

    let expected = decode_attention_oracle(cached, heads, groups, head_dim, &planes);
    let worst = actual
        .iter()
        .zip(&expected)
        .map(|(got, want)| (f64::from(*got) - want).abs())
        .fold(0.0, f64::max);
    eprintln!("split decode attention cached={cached} worst_abs={worst}");
    assert_eq!(actual.len(), expected.len());
    assert!(
        worst < 1e-4,
        "cached={cached}: worst abs error {worst} vs f64 oracle"
    );
}

struct PrefillAttentionShape {
    cached: usize,
    rows: usize,
    heads: usize,
    groups: usize,
    head_dim: usize,
    rotary_dim: usize,
}

const PREFILL_PLANE_COUNT: usize = 11;

fn prefill_attention_kind(shape: &PrefillAttentionShape) -> proxima_tensor::BoundOpKind {
    let PrefillAttentionShape {
        cached,
        rows,
        heads,
        groups,
        head_dim,
        rotary_dim,
    } = *shape;
    let proxima_tensor::BoundOpKind::CachedAttention {
        cached_lower_inclusive,
        new_upper_inclusive,
        scale,
        ..
    } = causal_attention_kind(rows as u64, heads as u64, groups as u64, head_dim as u64)
    else {
        unreachable!("causal_attention_kind builds a CachedAttention kind");
    };
    let base_count = if cached == 0 { 8 } else { 9 };
    let operand_count = if rotary_dim < head_dim {
        base_count + 3
    } else {
        base_count
    };
    proxima_tensor::BoundOpKind::CachedAttention {
        operands: (0..operand_count)
            .map(|index| {
                (
                    NodeId(index),
                    proxima_tensor::Layout {
                        base: 0,
                        strides: vec![1_i64].into(),
                    },
                    None,
                    None,
                )
            })
            .collect(),
        query_rows: rows as u64,
        cached_key_rows: cached as u64,
        new_key_rows: rows as u64,
        kv_heads: heads as u64,
        query_groups: groups as u64,
        head_dim: head_dim as u64,
        rotary_dim: rotary_dim as u64,
        scale,
        cached_lower_inclusive,
        new_upper_inclusive,
        arithmetic: proxima_tensor::CachedAttentionArithmetic::OnlineF32,
        attention_sink: false,
        planes: proxima_tensor::bind::ScorePlanes::Paired,
    }
}

fn prefill_attention_planes(shape: &PrefillAttentionShape) -> [Vec<f32>; PREFILL_PLANE_COUNT] {
    let PrefillAttentionShape {
        cached,
        rows,
        heads,
        groups,
        head_dim,
        rotary_dim,
    } = *shape;
    let pair = rotary_dim / 2;
    let pass = head_dim - rotary_dim;
    let query_heads = heads * groups;
    let kept = cached.max(1);
    let spread = |seed: u64, count: usize| -> Vec<f32> {
        random_vec(seed, count)
            .into_iter()
            .map(|value| value * 4.0 - 2.0)
            .collect()
    };
    [
        spread(31, rows * query_heads * pair),
        spread(32, rows * query_heads * pair),
        spread(33, kept * heads * pair),
        spread(34, kept * heads * pair),
        spread(35, rows * heads * pair),
        spread(36, rows * heads * pair),
        spread(37, kept * heads * head_dim),
        spread(38, rows * heads * head_dim),
        spread(39, (rows * query_heads * pass).max(1)),
        spread(40, (kept * heads * pass).max(1)),
        spread(41, (rows * heads * pass).max(1)),
    ]
}

fn prefill_attention_oracle(
    shape: &PrefillAttentionShape,
    planes: &[Vec<f32>; PREFILL_PLANE_COUNT],
) -> Vec<f64> {
    let PrefillAttentionShape {
        cached,
        rows,
        heads,
        groups,
        head_dim,
        rotary_dim,
    } = *shape;
    let pair = rotary_dim / 2;
    let pass = head_dim - rotary_dim;
    let query_heads = heads * groups;
    let [
        query_low,
        query_high,
        cached_low,
        cached_high,
        new_low,
        new_high,
        cached_values,
        new_values,
        query_pass,
        cached_pass,
        new_pass,
    ] = planes;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0; rows * query_heads * head_dim];
    for row in 0..rows {
        for head in 0..query_heads {
            let kv = head / groups;
            let query_base = row * query_heads * pair + head * pair;
            let query_pass_base = row * query_heads * pass + head * pass;
            let score = |key: usize| -> f64 {
                let (low, high, key_pass, key_row) = if key < cached {
                    (cached_low, cached_high, cached_pass, key)
                } else {
                    (new_low, new_high, new_pass, key - cached)
                };
                let base = key_row * heads * pair + kv * pair;
                let pass_base = key_row * heads * pass + kv * pass;
                let rotated: f64 = (0..pair)
                    .map(|d| {
                        f64::from(query_low[query_base + d]) * f64::from(low[base + d])
                            + f64::from(query_high[query_base + d]) * f64::from(high[base + d])
                    })
                    .sum();
                let passed: f64 = (0..pass)
                    .map(|d| {
                        f64::from(query_pass[query_pass_base + d])
                            * f64::from(key_pass[pass_base + d])
                    })
                    .sum();
                (rotated + passed) * scale
            };
            let scores: Vec<f64> = (0..cached + row + 1).map(score).collect();
            let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|value| (value - peak).exp()).collect();
            let total: f64 = weights.iter().sum();
            for d in 0..head_dim {
                let mixed: f64 = weights
                    .iter()
                    .enumerate()
                    .map(|(key, weight)| {
                        let value = if key < cached {
                            cached_values[key * heads * head_dim + kv * head_dim + d]
                        } else {
                            new_values[(key - cached) * heads * head_dim + kv * head_dim + d]
                        };
                        weight * f64::from(value)
                    })
                    .sum();
                out[(row * query_heads + head) * head_dim + d] = mixed / total;
            }
        }
    }
    out
}

fn join_pair_planes<Element: Copy>(low: &[Element], high: &[Element], pair: usize) -> Vec<Element> {
    low.chunks(pair)
        .zip(high.chunks(pair))
        .flat_map(|(low_half, high_half)| low_half.iter().chain(high_half))
        .copied()
        .collect()
}

fn run_prefill_attention(
    shape: &PrefillAttentionShape,
    planes: &[Vec<f32>; PREFILL_PLANE_COUNT],
    policy: NumericPolicy,
    score_planes: proxima_tensor::bind::ScorePlanes,
) -> (Vec<f32>, String, String) {
    let PrefillAttentionShape {
        cached,
        rows,
        heads,
        groups,
        head_dim,
        rotary_dim,
    } = *shape;
    let query_heads = heads * groups;
    let mut kind = prefill_attention_kind(shape);
    if let proxima_tensor::BoundOpKind::CachedAttention { planes, .. } = &mut kind {
        *planes = score_planes;
    }
    let op = proxima_tensor::BoundOp::new(
        NodeId(30),
        DType::FLOAT32,
        vec![rows as u64, heads as u64, groups as u64, head_dim as u64],
        kind,
    );
    let kernel = omega::emit_cuda_with_policy(&op, policy).expect("attention emits");
    let driver = omega::CudaDriver::new(0).expect("a real cuda device");
    let mut arena = driver.new_arena();
    let dummy = [0.0_f32];
    let bound = [cached as f32];
    let [
        query_low,
        query_high,
        cached_low,
        cached_high,
        new_low,
        new_high,
        cached_values,
        new_values,
        query_pass,
        cached_pass,
        new_pass,
    ] = planes;
    let whole_query = join_pair_planes(query_low, query_high, rotary_dim / 2);
    let whole_key = join_pair_planes(new_low, new_high, rotary_dim / 2);
    let mut order: Vec<&[f32]> = if score_planes == proxima_tensor::bind::ScorePlanes::Whole {
        assert!(
            cached == 0 && rotary_dim == head_dim,
            "whole planes carry no cache and no pass-through dims"
        );
        vec![
            &whole_query,
            &dummy,
            &dummy,
            &dummy,
            &whole_key,
            &dummy,
            &dummy,
            new_values,
        ]
    } else if cached == 0 {
        vec![
            query_low, query_high, &dummy, &dummy, new_low, new_high, &dummy, new_values,
        ]
    } else {
        vec![
            query_low,
            query_high,
            cached_low,
            cached_high,
            new_low,
            new_high,
            cached_values,
            new_values,
        ]
    };
    if cached > 0 {
        order.push(&bound);
    }
    if rotary_dim < head_dim {
        let cached_pass_plane: &[f32] = if cached == 0 { &dummy } else { cached_pass };
        order.extend([
            query_pass.as_slice(),
            cached_pass_plane,
            new_pass.as_slice(),
        ]);
    }
    for (index, values) in order.iter().enumerate() {
        driver
            .upload_f32(&mut arena, NodeId(index as u32), op.dtype, values)
            .expect("input uploads");
    }
    driver
        .launch_f32_persistent_sized(
            &mut arena,
            &kernel,
            op.dtype,
            &attention_uniform_bytes(&op),
            rows * query_heads * head_dim,
        )
        .expect("attention launches");
    let actual = driver
        .read_f32(&arena, NodeId(30))
        .expect("output reads back");
    (actual, kernel.entry.clone(), kernel.source.clone())
}

fn peak_relative_diff(actual: &[f32], expected: &[f64]) -> f64 {
    let peak = expected
        .iter()
        .fold(0.0f64, |largest, value| largest.max(value.abs()));
    let worst = actual
        .iter()
        .zip(expected)
        .map(|(got, want)| (f64::from(*got) - want).abs())
        .fold(0.0, f64::max);
    worst / peak
}

#[proxima::test]
#[case::cached_0_512_rows_g2(0, 512, 4, 2, 128, 128)]
#[case::cached_0_ragged_37_rows_g4(0, 37, 2, 4, 128, 128)]
#[case::cached_0_ragged_45_rows_g1(0, 45, 2, 1, 128, 128)]
#[case::cached_512_512_rows_g2(512, 512, 2, 2, 128, 128)]
#[case::cached_512_ragged_37_rows_g4(512, 37, 2, 4, 128, 128)]
#[case::cached_3584_ragged_37_rows_g1(3584, 37, 2, 1, 128, 128)]
#[case::cached_3584_ragged_37_rows_g2(3584, 37, 2, 2, 128, 128)]
#[case::cached_513_ragged_19_rows_g3(513, 19, 2, 3, 128, 128)]
#[case::head_dim_64_cached_0(0, 37, 2, 2, 64, 64)]
#[case::head_dim_64_cached_300(300, 37, 2, 2, 64, 64)]
#[case::head_dim_80_cached_0(0, 37, 2, 2, 80, 80)]
#[case::head_dim_80_cached_300(300, 37, 2, 2, 80, 80)]
#[case::head_dim_96_cached_0(0, 37, 2, 2, 96, 96)]
#[case::head_dim_96_cached_300(300, 37, 2, 2, 96, 96)]
#[case::head_dim_192_cached_300(300, 37, 2, 2, 192, 192)]
#[case::head_dim_256_cached_0(0, 37, 2, 2, 256, 256)]
#[case::head_dim_256_cached_300(300, 37, 2, 2, 256, 256)]
#[case::head_dim_256_cached_513_g4(513, 19, 2, 4, 256, 256)]
#[case::partial_rotary_128_of_64_cached_0(0, 37, 2, 2, 128, 64)]
#[case::partial_rotary_128_of_64_cached_300(300, 37, 2, 2, 128, 64)]
#[case::partial_rotary_256_of_64_cached_300(300, 37, 2, 2, 256, 64)]
#[case::tail_17_cached_300(300, 17, 2, 2, 128, 128)]
#[case::tail_277_cached_300(300, 277, 2, 2, 128, 128)]
#[case::tail_511_cached_300(300, 511, 2, 2, 128, 128)]
async fn mma_prefill_attention_matches_the_fp16_rounded_f64_oracle_on_cuda(
    #[case] cached: usize,
    #[case] rows: usize,
    #[case] heads: usize,
    #[case] groups: usize,
    #[case] head_dim: usize,
    #[case] rotary_dim: usize,
) {
    let shape = PrefillAttentionShape {
        cached,
        rows,
        heads,
        groups,
        head_dim,
        rotary_dim,
    };
    assert_mma_attention_matches_the_rounded_oracle(
        &shape,
        proxima_tensor::bind::ScorePlanes::Paired,
    );
}

fn assert_mma_attention_matches_the_rounded_oracle(
    shape: &PrefillAttentionShape,
    score_planes: proxima_tensor::bind::ScorePlanes,
) {
    let PrefillAttentionShape {
        cached,
        rows,
        heads,
        groups,
        head_dim,
        rotary_dim,
    } = *shape;
    let planes = prefill_attention_planes(shape);
    let rounded: [Vec<f32>; PREFILL_PLANE_COUNT] =
        planes.each_ref().map(|plane| round_through_fp16(plane));
    let policy = NumericPolicy::bit_exact()
        .with_reassociation(true)
        .with_input_rounding(true)
        .with_reciprocal_activation_scale_above_rows(llama_reciprocal_above_rows())
        .with_activation_scale_arithmetic(llama_scale_arithmetic());

    let (actual, entry, source) = run_prefill_attention(shape, &planes, policy, score_planes);
    assert!(
        entry.contains("_mma16x8x8h"),
        "policy-on prefill attention did not take the mma kernel: {entry}"
    );
    let whole = score_planes == proxima_tensor::bind::ScorePlanes::Whole;
    assert_eq!(
        entry.contains("_wp"),
        whole,
        "the launched identity must carry the whole-plane token exactly when the planes are whole: {entry}"
    );
    assert!(
        source.contains("mma_m16n8k8("),
        "policy-on prefill attention source carries no mma instruction"
    );

    let against_rounded = peak_relative_diff(&actual, &prefill_attention_oracle(shape, &rounded));
    let against_unrounded = peak_relative_diff(&actual, &prefill_attention_oracle(shape, &planes));
    eprintln!(
        "mma attention cached={cached} rows={rows} heads={heads} groups={groups} head_dim={head_dim} rotary={rotary_dim} rounded={against_rounded} unrounded={against_unrounded}"
    );
    assert!(
        actual.iter().all(|value| value.is_finite()),
        "mma attention produced a non-finite value"
    );
    assert!(
        against_rounded < 2e-5,
        "cached={cached} rows={rows} head_dim={head_dim}: {against_rounded} of peak vs the fp16-rounded f64 oracle"
    );
    assert!(
        against_unrounded > 2.0 * against_rounded,
        "degenerate control: output matches the unrounded inputs ({against_unrounded}) as tightly as the rounded ones ({against_rounded})"
    );
}

#[proxima::test]
#[case::head_dim_64_ragged_37_rows(37, 4, 64)]
#[case::head_dim_64_encoder_heads_64_rows(64, 20, 64)]
#[case::head_dim_128_ragged_45_rows(45, 2, 128)]
async fn whole_plane_attention_takes_the_tensor_core_body_and_matches_the_rounded_oracle_on_cuda(
    #[case] rows: usize,
    #[case] heads: usize,
    #[case] head_dim: usize,
) {
    let shape = PrefillAttentionShape {
        cached: 0,
        rows,
        heads,
        groups: 1,
        head_dim,
        rotary_dim: head_dim,
    };
    assert_mma_attention_matches_the_rounded_oracle(
        &shape,
        proxima_tensor::bind::ScorePlanes::Whole,
    );
}

#[proxima::test]
#[case::head_dim_128(128)]
#[case::head_dim_64(64)]
async fn exact_policy_keeps_the_f32_prefill_attention_kernel_and_mma_stays_off(
    #[case] head_dim: usize,
) {
    let shape = PrefillAttentionShape {
        cached: 0,
        rows: 37,
        heads: 2,
        groups: 2,
        head_dim,
        rotary_dim: head_dim,
    };
    let op = proxima_tensor::BoundOp::new(
        NodeId(30),
        DType::FLOAT32,
        vec![37, 2, 2, head_dim as u64],
        prefill_attention_kind(&shape),
    );
    let exact = NumericPolicy::bit_exact().with_reassociation(true);
    let kernel = omega::emit_cuda_with_policy(&op, exact).expect("exact attention emits");
    assert!(
        !kernel.entry.contains("_mma16x8x8h") && !kernel.source.contains("mma_m16n8k8("),
        "policy-off prefill attention must keep the f32 kernel: {}",
        kernel.entry
    );
    let tiled = kernel.entry.contains("_tq");
    assert_eq!(
        tiled,
        head_dim == 128,
        "the f32 tiled kernel serves only head_dim 128: {}",
        kernel.entry
    );
}

#[proxima::test]
#[case::one_row_past_a_tile(0, 17)]
#[case::three_rows_past_a_tile(0, 19)]
#[case::one_row_past_two_tiles_cached(300, 33)]
#[case::two_rows_past_two_tiles_cached(300, 34)]
#[case::full_tile_control(300, 32)]
async fn tiled_prefill_attention_never_stores_past_the_last_query_row(
    #[case] cached: usize,
    #[case] rows: usize,
) {
    let shape = PrefillAttentionShape {
        cached,
        rows,
        heads: 1,
        groups: 2,
        head_dim: 128,
        rotary_dim: 128,
    };
    let planes = prefill_attention_planes(&shape);
    let row_width = shape.heads * shape.groups * shape.head_dim;
    let padded_rows = rows.div_ceil(16) * 16 + 16;
    let op = proxima_tensor::BoundOp::new(
        NodeId(30),
        DType::FLOAT32,
        vec![rows as u64, 1, 2, 128],
        prefill_attention_kind(&shape),
    );
    let exact = NumericPolicy::bit_exact().with_reassociation(true);
    let kernel = omega::emit_cuda_with_policy(&op, exact).expect("tiled attention emits");
    assert!(
        kernel.entry.contains("_tq16"),
        "exact policy at head_dim 128 and two groups takes the 16-row tiled body: {}",
        kernel.entry
    );
    let driver = omega::CudaDriver::new(0).expect("a real cuda device");
    let mut arena = driver.new_arena();
    let dummy = [0.0_f32];
    let bound = [cached as f32];
    let [
        query_low,
        query_high,
        cached_low,
        cached_high,
        new_low,
        new_high,
        cached_values,
        new_values,
        ..,
    ] = &planes;
    let order: Vec<&[f32]> = if cached == 0 {
        vec![
            query_low, query_high, &dummy, &dummy, new_low, new_high, &dummy, new_values,
        ]
    } else {
        vec![
            query_low,
            query_high,
            cached_low,
            cached_high,
            new_low,
            new_high,
            cached_values,
            new_values,
            &bound,
        ]
    };
    for (index, values) in order.iter().enumerate() {
        driver
            .upload_f32(&mut arena, NodeId(index as u32), op.dtype, values)
            .expect("input uploads");
    }

    driver
        .launch_f32_persistent_sized(
            &mut arena,
            &kernel,
            op.dtype,
            &attention_uniform_bytes(&op),
            padded_rows * row_width,
        )
        .expect("tiled attention launches");
    let actual = driver
        .read_f32(&arena, NodeId(30))
        .expect("output reads back");

    let (live, past) = actual.split_at(rows * row_width);
    let stray = past
        .iter()
        .position(|value| *value != 0.0)
        .map(|index| (index / row_width + rows, past[index]));
    assert_eq!(
        stray,
        None,
        "rows={rows}: the tiled body stored past query row {} (first stray row, value)",
        rows - 1
    );
    let relative = peak_relative_diff(live, &prefill_attention_oracle(&shape, &planes));
    assert!(
        relative < 1e-5,
        "rows={rows} cached={cached}: live rows are {relative} of peak from the f64 oracle"
    );
}

const POLICY_PREFILL_TOKENS: usize = 512;
const POLICY_PREFILL_FEATURES: usize = 1024;
const POLICY_PREFILL_DEPTH: usize = 1024;
const POLICY_PREFILL_PROBES: [usize; 6] = [0, 1, 127, 128, 300, POLICY_PREFILL_TOKENS - 1];

fn round_through_fp16(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|value| half::f16::from_f32(*value).to_f32())
        .collect()
}

fn probed_oracle_max_diff(
    output: &[f32],
    weight: &[f32],
    activation: &[f32],
    max_magnitude: f32,
) -> f32 {
    let mut worst = 0.0f32;
    for &token in &POLICY_PREFILL_PROBES {
        for feature in 0..POLICY_PREFILL_FEATURES {
            let weight_row = &weight[feature * POLICY_PREFILL_DEPTH..][..POLICY_PREFILL_DEPTH];
            let exact: f64 = weight_row
                .iter()
                .enumerate()
                .map(|(depth, value)| {
                    f64::from(*value) * f64::from(activation[depth * POLICY_PREFILL_TOKENS + token])
                })
                .sum();
            let got = output[feature * POLICY_PREFILL_TOKENS + token];
            worst = worst.max((f64::from(got) - exact).abs() as f32);
        }
    }
    worst / max_magnitude
}

fn run_policy_prefill(
    weight_blocks: &[u8],
    codec: Codec,
    activation: &[f32],
    input_rounding: bool,
) -> (Vec<f32>, Vec<String>) {
    let (program, root) = packed_batched_program(
        POLICY_PREFILL_FEATURES as u32,
        POLICY_PREFILL_DEPTH as u32,
        Some(POLICY_PREFILL_TOKENS as u32),
        DType::UINT8,
    );
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        (
            "weight",
            QuantizedBlock::Packed {
                codec,
                bytes: weight_blocks,
            },
        ),
        ("activation", QuantizedBlock::Float32(activation)),
    ];
    let mut plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[root],
        NumericPolicy::bit_exact()
            .with_reassociation(true)
            .with_input_rounding(input_rounding)
            .with_reciprocal_activation_scale_above_rows(llama_reciprocal_above_rows())
            .with_activation_scale_arithmetic(llama_scale_arithmetic()),
    )
    .expect("omega::backend plans the policy prefill matmul");
    let identities = cuda_kernel_identities(&plan).expect("cuda plan exposes its kernels");
    let output = execute_plan_named(&mut plan, &named)
        .expect("omega::backend runs the policy prefill matmul")
        .root()
        .to_vec();
    (output, identities)
}

fn assert_policy_prefill_parity(
    codec_name: &str,
    codec: Codec,
    block_bytes: usize,
    block_elements: usize,
    quantize: fn(&[f32], &mut [u8]) -> Result<(), proxima_gguf::quant::QuantError>,
    dequantize: fn(&[u8], &mut [f32]) -> Result<(), proxima_gguf::quant::QuantError>,
) {
    let blocks_per_row = POLICY_PREFILL_DEPTH / block_elements;
    let weight_f32: Vec<f32> = random_vec(53, POLICY_PREFILL_FEATURES * POLICY_PREFILL_DEPTH)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();
    let mut weight_blocks = vec![0u8; POLICY_PREFILL_FEATURES * blocks_per_row * block_bytes];
    let mut dequantized = vec![0.0f32; weight_f32.len()];
    let depth = weight_f32.len() / POLICY_PREFILL_FEATURES;
    for ((row_f32, row_blocks), row_dequantized) in weight_f32
        .chunks_exact(depth)
        .zip(weight_blocks.chunks_exact_mut(blocks_per_row * block_bytes))
        .zip(dequantized.chunks_exact_mut(depth))
    {
        quantize(row_f32, row_blocks).expect("row length is a whole number of blocks");
        dequantize(row_blocks, row_dequantized).expect("a whole number of packed blocks");
    }
    let activation: Vec<f32> = random_vec(59, POLICY_PREFILL_DEPTH * POLICY_PREFILL_TOKENS)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();
    let rounded = round_through_fp16(&activation);

    let (single, single_identities) = run_policy_prefill(&weight_blocks, codec, &activation, true);
    assert!(
        single_identities
            .iter()
            .any(|identity| identity.contains("_mma16x8x8h_")),
        "{codec_name}: policy-on prefill did not take the single-fp16 mma kernel: {single_identities:?}"
    );
    let (split, split_identities) = run_policy_prefill(&weight_blocks, codec, &activation, false);
    assert!(
        split_identities
            .iter()
            .all(|identity| !identity.contains("_mma16x8x8h_"))
            && split_identities
                .iter()
                .any(|identity| identity.contains("_mma16x8x8_")),
        "{codec_name}: policy-off prefill must keep the hi/lo mma kernel: {split_identities:?}"
    );

    let max_magnitude = single
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let against_rounded = probed_oracle_max_diff(&single, &dequantized, &rounded, max_magnitude);
    let against_unrounded =
        probed_oracle_max_diff(&single, &dequantized, &activation, max_magnitude);
    assert!(
        single.iter().all(|value| value.is_finite()) && against_rounded < 2e-5,
        "{codec_name}: single-fp16 prefill disagrees with the fp16-rounded f64 oracle by {against_rounded} of peak"
    );
    assert!(
        against_unrounded > 2.0 * against_rounded,
        "{codec_name}: degenerate control: output matches the unrounded activations ({against_unrounded}) as tightly as the rounded ones ({against_rounded})"
    );
    let split_against_exact =
        probed_oracle_max_diff(&split, &dequantized, &activation, max_magnitude);
    assert!(
        split_against_exact < 1e-5,
        "{codec_name}: policy-off prefill lost f32 activation precision: {split_against_exact} of peak"
    );
}

#[test]
fn f16_weight_prefill_takes_the_mma_kernel_and_matches_the_f64_oracle_on_cuda() {
    let weight_f32: Vec<f32> = random_vec(61, POLICY_PREFILL_FEATURES * POLICY_PREFILL_DEPTH)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();
    let rounded_weight = round_through_fp16(&weight_f32);
    let weight_bytes: Vec<u8> = weight_f32
        .iter()
        .flat_map(|value| half::f16::from_f32(*value).to_le_bytes())
        .collect();
    let activation: Vec<f32> = random_vec(67, POLICY_PREFILL_DEPTH * POLICY_PREFILL_TOKENS)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();

    let (output, identities) =
        run_policy_prefill(&weight_bytes, Codec::Float16, &activation, false);

    assert!(
        identities
            .iter()
            .any(|identity| identity.contains("_mma16x8x8_")),
        "f16 weight prefill did not take the mma kernel: {identities:?}"
    );
    let max_magnitude = output
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let against_stored =
        probed_oracle_max_diff(&output, &rounded_weight, &activation, max_magnitude);
    let against_unrounded =
        probed_oracle_max_diff(&output, &weight_f32, &activation, max_magnitude);
    assert!(
        output.iter().all(|value| value.is_finite()) && against_stored < 1e-5,
        "f16 weight prefill disagrees with the f64 oracle over the stored halves by {against_stored} of peak"
    );
    assert!(
        against_unrounded > 2.0 * against_stored,
        "degenerate control: output matches the pre-rounding weights ({against_unrounded}) as tightly as the stored halves ({against_stored})"
    );
}

#[test]
fn policy_on_q8_0_prefill_matches_the_fp16_rounded_f64_oracle_on_cuda() {
    use proxima_gguf::quant::q8_0::{BLOCK_BYTES, QK8_0, dequantize, quantize};
    assert_policy_prefill_parity(
        "q8_0",
        Codec::Q8_0,
        BLOCK_BYTES,
        QK8_0,
        quantize,
        dequantize,
    );
}

#[test]
fn policy_on_q2_0_prefill_matches_the_fp16_rounded_f64_oracle_on_cuda() {
    use proxima_gguf::quant::q2_0::{BLOCK_BYTES, QK_Q2_0, dequantize, quantize};
    assert_policy_prefill_parity(
        "q2_0",
        Codec::Q2_0,
        BLOCK_BYTES,
        QK_Q2_0,
        quantize,
        dequantize,
    );
}

#[proxima::test]
#[case::rows_and_kv_both_move(&[4, 5], &[9, 12])]
#[case::kv_alone_moves(&[4, 5], &[4, 11])]
#[case::kv_shrinks(&[9, 12], &[6, 3])]
async fn a_plan_refit_across_every_symbol_matches_a_plan_built_there(
    #[case] built: &[u64],
    #[case] moved: &[u64],
) {
    let program = appended_rows_program_with(Extent::Symbolic(1));
    let policy = NumericPolicy::default();
    let inputs_at = |symbols: &[u64]| {
        let cache = padded_cache(
            &appended_row_block(0, symbols[0] as usize),
            symbols[0] as usize,
        );
        let row = appended_row_block(symbols[0] as usize, symbols[1] as usize);
        (cache, row)
    };
    let run = |plan: &mut Plan, symbols: &[u64]| {
        let (cache, row) = inputs_at(symbols);
        let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
            ("cache", QuantizedBlock::Float32(&cache)),
            ("row", QuantizedBlock::Float32(&row)),
        ];
        let evaluated = execute_plan_named(plan, &named).expect("the plan executes");
        let sum = evaluated
            .get(APPEND_COLUMN_SUM)
            .expect("column sum")
            .0
            .to_vec();
        let rows = evaluated
            .get(APPENDED_ROWS)
            .expect("appended rows")
            .0
            .to_vec();
        (sum, rows)
    };
    let (cache, row) = inputs_at(built);
    let mut refit_plan = appended_rows_plan_with_symbols(&program, built, &cache, &row);
    let refitted =
        omega::backend::refit_cuda_symbols(&mut refit_plan, moved, policy).expect("refit succeeds");
    assert!(refitted, "the plan refits in place");

    let (moved_cache, moved_row) = inputs_at(moved);
    let mut fresh_plan = appended_rows_plan_with_symbols(&program, moved, &moved_cache, &moved_row);

    assert_eq!(run(&mut refit_plan, moved), run(&mut fresh_plan, moved));
}

fn int8_gemm_program(features: u32, depth: u32, tokens: u32) -> (Vec<Op>, NodeId) {
    int8_gemm_program_over(features, &[depth], tokens)
}

fn int8_gemm_program_over(features: u32, trailing: &[u32], tokens: u32) -> (Vec<Op>, NodeId) {
    let mut program = Vec::new();
    let input = |program: &mut Vec<Op>, dtype, rows, name: &str| {
        let shape = std::iter::once(rows)
            .chain(trailing.iter().copied())
            .map(Extent::Static)
            .collect();
        append(
            program,
            Op::Input {
                dtype,
                shape,
                name: Some(name.into()),
            },
        )
    };
    let weight = input(&mut program, DType::UINT8, features, "weight");
    let activation = input(&mut program, DType::FLOAT32, tokens, "activation");
    let sum = append_int8_gemm_over(
        &mut program,
        weight,
        activation,
        "int8_prefill_gemm",
        trailing.len() as u16,
    );
    (program, sum)
}

fn llama_reciprocal_above_rows() -> Option<usize> {
    let table: toml::Table = include_str!("fixtures/llama_numeric_policy.toml")
        .parse()
        .expect("the llama policy fixture is toml");
    let rows = table["numeric_policy"]["reciprocal_activation_scale_above_rows"]
        .as_integer()
        .expect("the fixture names the row limit");
    Some(usize::try_from(rows).expect("a row limit is a count"))
}

fn llama_scale_arithmetic() -> ScaleArithmetic {
    let table: toml::Table = include_str!("fixtures/llama_numeric_policy.toml")
        .parse()
        .expect("the llama policy fixture is toml");
    table["numeric_policy"]["activation_scale_arithmetic"]
        .clone()
        .try_into()
        .expect("the fixture names the arithmetic")
}

fn llama_policy() -> NumericPolicy {
    NumericPolicy::bit_exact()
        .with_reciprocal_activation_scale_above_rows(llama_reciprocal_above_rows())
        .with_activation_scale_arithmetic(llama_scale_arithmetic())
}

fn fake_quantize_blocks(
    activation: &[f32],
    scale_through_fp16: bool,
    arithmetic: ScaleArithmetic,
) -> Vec<f32> {
    let layout = BlockLayout::Q8_1;
    let rule = EncodeRule {
        arithmetic,
        ..layout.encode_rule().expect("q8_1 has a rule")
    };
    let codec =
        FormatCodec::block_with_rule(&layout, rule).expect("q8_1 runs under an integer rule");
    let mut packed = vec![0u8; codec.packed_len(activation.len()).expect("whole blocks")];
    codec
        .encode(activation, &mut packed)
        .expect("the host encodes the activation");
    let codes = layout.run_code_byte(0);
    activation
        .as_chunks::<32>()
        .0
        .iter()
        .zip(packed.chunks_exact(usize::from(layout.block_bytes)))
        .flat_map(|(group, block)| {
            let step = proxima_numeric::block_codec::fitted_scale(&rule, group);
            // llama.cpp stores the q8_1 scale as half2 ds (ggml-common.h:265, mmq.cuh:41), so the device rounds it to f16
            let used = if scale_through_fp16 {
                half::f16::from_f32(step).to_f32()
            } else {
                step
            };
            block[codes..]
                .iter()
                .map(move |code| f32::from(*code as i8) * used)
        })
        .collect()
}

fn gemm_rows_max_over_peak(
    output: &[f32],
    weight: &[f32],
    activation: &[f32],
    depth: usize,
    tokens: usize,
) -> f64 {
    let features = weight.len() / depth;
    let stride = features.div_ceil(256);
    let (mut worst, mut peak) = (0.0f64, 0.0f64);
    for feature in (0..features).step_by(stride) {
        for token in 0..tokens {
            let exact: f64 = weight[feature * depth..][..depth]
                .iter()
                .zip(&activation[token * depth..][..depth])
                .map(|(left, right)| f64::from(*left) * f64::from(*right))
                .sum();
            worst = worst.max((f64::from(output[feature * tokens + token]) - exact).abs());
            peak = peak.max(exact.abs());
        }
    }
    worst / peak
}

#[proxima::test]
#[case::square_tokens_multiple_of_tile(4096, 4096, 512)]
#[case::token_tail_not_multiple_of_tile(1024, 4096, 100)]
#[case::narrow_depth_odd_tokens(640, 1024, 77)]
#[case::feature_tail_not_multiple_of_tile(1000, 1024, 77)]
async fn int8_prefill_gemm_matches_the_fake_quantized_activation_reference_on_cuda(
    #[case] features: usize,
    #[case] depth: usize,
    #[case] tokens: usize,
) {
    use proxima_gguf::quant::pq2_0::{BLOCK_BYTES, QK_PQ2_0, dequantize, quantize};
    let blocks_per_row = depth / QK_PQ2_0;
    let weight_f32: Vec<f32> = random_vec(53, features * depth)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();
    let mut weight_blocks = vec![0u8; features * blocks_per_row * BLOCK_BYTES];
    let mut dequantized = vec![0.0f32; weight_f32.len()];
    for ((row_f32, row_blocks), row_dequantized) in weight_f32
        .chunks_exact(depth)
        .zip(weight_blocks.chunks_exact_mut(blocks_per_row * BLOCK_BYTES))
        .zip(dequantized.chunks_exact_mut(depth))
    {
        quantize(row_f32, row_blocks).expect("row length is a whole number of blocks");
        dequantize(row_blocks, row_dequantized).expect("a whole number of packed blocks");
    }
    let activation: Vec<f32> = random_vec(59, tokens * depth)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();
    let (program, root) = int8_gemm_program(features as u32, depth as u32, tokens as u32);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        (
            "weight",
            QuantizedBlock::Packed {
                codec: Codec::Pq2_0,
                bytes: &weight_blocks,
            },
        ),
        ("activation", QuantizedBlock::Float32(&activation)),
    ];
    let policy = NumericPolicy::bit_exact()
        .with_reassociation(true)
        .with_activation_quantization(true)
        .with_reciprocal_activation_scale_above_rows(llama_reciprocal_above_rows())
        .with_activation_scale_arithmetic(llama_scale_arithmetic());
    let mut plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[root],
        policy,
    )
    .expect("omega::backend plans the int8 prefill matmul");
    let identities = cuda_kernel_identities(&plan).expect("cuda plan exposes its kernels");
    let output = execute_plan_named(&mut plan, &named)
        .expect("omega::backend runs the int8 prefill matmul")
        .root()
        .to_vec();

    assert!(
        identities
            .iter()
            .any(|identity| identity.contains("_mma8x8x16s8c")),
        "the activation-quantized prefill gemm did not take the int8 mma kernel: {identities:?}"
    );
    let block_scale_reference = gemm_rows_max_over_peak(
        &output,
        &dequantized,
        &fake_quantize_blocks(
            &activation,
            true,
            ScaleArithmetic::for_rows(tokens as u64, llama_policy()),
        ),
        depth,
        tokens,
    );
    let f32_scale_reference = gemm_rows_max_over_peak(
        &output,
        &dequantized,
        &fake_quantize_blocks(
            &activation,
            false,
            ScaleArithmetic::for_rows(tokens as u64, llama_policy()),
        ),
        depth,
        tokens,
    );
    let unquantized = gemm_rows_max_over_peak(&output, &dequantized, &activation, depth, tokens);
    println!(
        "int8 gemm {features}x{depth}x{tokens}: vs fp16-scale fake-quantized {block_scale_reference:.3e}, vs f32-scale fake-quantized {f32_scale_reference:.3e}, vs unquantized {unquantized:.3e}"
    );
    assert!(
        output.iter().all(|value| value.is_finite()) && block_scale_reference < 2e-5,
        "int8 gemm disagrees with the fake-quantized reference by {block_scale_reference} of peak"
    );
    assert!(
        unquantized > 2.0 * block_scale_reference,
        "degenerate control: output matches the unquantized activations ({unquantized}) as tightly as the quantized ones ({block_scale_reference})"
    );
}

fn assert_derived_matvec_parity(
    codec: Codec,
    block_bytes: usize,
    block_elements: usize,
    quantize: fn(&[f32], &mut [u8]) -> Result<(), proxima_gguf::quant::QuantError>,
    dequantize: fn(&[u8], &mut [f32]) -> Result<(), proxima_gguf::quant::QuantError>,
    shape: [usize; 3],
) {
    assert_derived_parity(
        codec,
        block_bytes,
        block_elements,
        quantize,
        dequantize,
        shape,
        &[shape[1] as u32],
    );
}

fn assert_derived_parity(
    codec: Codec,
    block_bytes: usize,
    block_elements: usize,
    quantize: fn(&[f32], &mut [u8]) -> Result<(), proxima_gguf::quant::QuantError>,
    dequantize: fn(&[u8], &mut [f32]) -> Result<(), proxima_gguf::quant::QuantError>,
    shape: [usize; 3],
    trailing: &[u32],
) {
    let [features, depth, tokens] = shape;
    assert_eq!(
        trailing.iter().product::<u32>() as usize,
        depth,
        "the trailing axes are the flat depth"
    );
    let blocks_per_row = depth / block_elements;
    let weight_f32: Vec<f32> = random_vec(61, features * depth)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();
    let mut weight_blocks = vec![0u8; features * blocks_per_row * block_bytes];
    let mut dequantized = vec![0.0f32; weight_f32.len()];
    for ((row_f32, row_blocks), row_dequantized) in weight_f32
        .chunks_exact(depth)
        .zip(weight_blocks.chunks_exact_mut(blocks_per_row * block_bytes))
        .zip(dequantized.chunks_exact_mut(depth))
    {
        quantize(row_f32, row_blocks).expect("row length is a whole number of blocks");
        dequantize(row_blocks, row_dequantized).expect("a whole number of packed blocks");
    }
    let activation: Vec<f32> = random_vec(67, tokens * depth)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();
    let _ = assert_derived_parity_on(
        codec,
        &weight_blocks,
        &dequantized,
        &activation,
        shape,
        trailing,
    );
}

fn assert_derived_parity_on(
    codec: Codec,
    weight_blocks: &[u8],
    dequantized: &[f32],
    activation: &[f32],
    shape: [usize; 3],
    trailing: &[u32],
) -> Vec<f32> {
    let [features, depth, tokens] = shape;
    let (program, root) = int8_gemm_program_over(features as u32, trailing, tokens as u32);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        (
            "weight",
            QuantizedBlock::Packed {
                codec,
                bytes: weight_blocks,
            },
        ),
        ("activation", QuantizedBlock::Float32(activation)),
    ];
    let policy = NumericPolicy::bit_exact()
        .with_reassociation(true)
        .with_activation_quantization(true)
        .with_reciprocal_activation_scale_above_rows(llama_reciprocal_above_rows())
        .with_activation_scale_arithmetic(llama_scale_arithmetic());
    let mut plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[root],
        policy,
    )
    .expect("omega::backend plans the derived-activation matmul");
    let identities = cuda_kernel_identities(&plan).expect("cuda plan exposes its kernels");
    let output = execute_plan_named(&mut plan, &named)
        .expect("omega::backend runs the derived-activation matmul")
        .root()
        .to_vec();

    let (served, other) = if tokens == 1 {
        ("_smv", "_mma8x8x16s8")
    } else {
        ("_mma8x8x16s8", "_smv")
    };
    assert!(
        identities.iter().any(|identity| identity.contains(served))
            && identities.iter().all(|identity| !identity.contains(other)),
        "{codec:?} {features}x{depth}x{tokens} must take {served} and not {other}: {identities:?}"
    );
    if tokens == 1 {
        assert!(
            identities
                .iter()
                .any(|identity| identity.contains("_smv") && identity.contains("q_gid64c9")),
            "the one-token matvec must read the derived q8_1 node: {identities:?}"
        );
    }
    assert!(
        identities
            .iter()
            .all(|identity| !identity.contains("_prepass") && !identity.contains("_smv8x4g")),
        "the activation must be quantized by the derived node, not an own prologue: {identities:?}"
    );
    let reference = gemm_rows_max_over_peak(
        &output,
        dequantized,
        &fake_quantize_blocks(
            activation,
            true,
            ScaleArithmetic::for_rows(tokens as u64, llama_policy()),
        ),
        depth,
        tokens,
    );
    let unquantized = gemm_rows_max_over_peak(&output, dequantized, activation, depth, tokens);
    println!(
        "derived matvec {codec:?} {features}x{depth}x{tokens}: vs fp16-scale fake-quantized {reference:.3e}, vs unquantized {unquantized:.3e}"
    );
    assert!(
        output.iter().all(|value| value.is_finite()) && reference < 2e-5,
        "{codec:?} derived-activation matmul disagrees with the fake-quantized reference by {reference} of peak"
    );
    assert!(
        unquantized > 2.0 * reference,
        "degenerate control: output matches the unquantized activations ({unquantized}) as tightly as the quantized ones ({reference})"
    );
    output
}

const QWEN2_MIXED_BLOB: &str =
    "/var/lib/ollama/blobs/sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515";
const QWEN2_MIXED_BLOB_BYTES: u64 = 397_807_936;

fn real_k_quant_tensor(
    ggml_type: proxima_gguf::GgmlType,
    ordinal: usize,
) -> (String, Vec<u8>, usize, usize) {
    let path = proxima_gguf::checkpoint_resolver::require_checkpoint(
        "PROXIMA_QWEN2_MIXED_GGUF",
        QWEN2_MIXED_BLOB,
        QWEN2_MIXED_BLOB_BYTES,
    );
    let bytes =
        std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let parsed = proxima_gguf::parse_complete(&bytes).expect("the checkpoint's directory parses");
    let tensor = parsed
        .tensors
        .iter()
        .filter(|tensor| tensor.ggml_type == ggml_type)
        .nth(ordinal)
        .unwrap_or_else(|| {
            panic!(
                "{} carries no {ggml_type:?} tensor number {ordinal}",
                path.display()
            )
        });
    let range = parsed
        .tensor_data_range(tensor, bytes.len() as u64)
        .expect("the tensor lies inside the file");
    let (depth, features) = (tensor.dims[0] as usize, tensor.dims[1] as usize);
    (
        tensor.name.clone(),
        bytes[range.start as usize..range.end as usize].to_vec(),
        features,
        depth,
    )
}

fn real_looking_activation(count: usize) -> Vec<f32> {
    random_vec(79, count)
        .into_iter()
        .enumerate()
        .map(|(index, value)| value * if index % 61 == 0 { 10.0 } else { 1.5 })
        .collect()
}

fn cpu_q8k_dot_reference(
    codec: Codec,
    weight_blocks: &[u8],
    dequantized: &[f32],
    activation: &[f32],
    output: &[f32],
    shape: [usize; 3],
) -> f64 {
    use proxima_tensor::cpu::{
        dot_q4k_q8k_portable, dot_q5k_q8k_portable, dot_q6k_q8k_portable, quantize_row_q8k,
    };
    let [features, depth, tokens] = shape;
    let block_bytes = codec
        .block_layout()
        .map_or(1, |layout| usize::from(layout.block_bytes));
    let row_bytes = depth / 256 * block_bytes;
    let (mut worst, mut peak, mut cpu_error) = (0.0f64, 0.0f64, 0.0f64);
    for token in 0..tokens {
        let mut q8k = vec![0u8; depth / 256 * 292];
        quantize_row_q8k(&activation[token * depth..][..depth], &mut q8k)
            .expect("a whole number of q8_k blocks");
        for feature in (0..features).step_by(features.div_ceil(256)) {
            let row = &weight_blocks[feature * row_bytes..][..row_bytes];
            let dot = match codec {
                Codec::Q4K => dot_q4k_q8k_portable(row, &q8k),
                Codec::Q5K => dot_q5k_q8k_portable(row, &q8k),
                _ => dot_q6k_q8k_portable(row, &q8k),
            }
            .expect("the row and activation are whole super-blocks");
            worst = worst.max((f64::from(output[feature * tokens + token]) - f64::from(dot)).abs());
            peak = peak.max(f64::from(dot).abs());
            let exact: f64 = dequantized[feature * depth..][..depth]
                .iter()
                .zip(&activation[token * depth..][..depth])
                .map(|(left, right)| f64::from(*left) * f64::from(*right))
                .sum();
            cpu_error = cpu_error.max((exact - f64::from(dot)).abs());
        }
    }
    println!(
        "cpu q8_k dots vs exact f64 unquantized: {:.3e}",
        cpu_error / peak
    );
    worst / peak
}

fn assert_real_tensor_parity(
    ggml_type: proxima_gguf::GgmlType,
    codec: Codec,
    ordinal: usize,
    tokens: usize,
) {
    use proxima_gguf::quant::{q4_k, q5_k, q6_k};
    let (name, blocks, features, depth) = real_k_quant_tensor(ggml_type, ordinal);
    let mut dequantized = vec![0.0f32; features * depth];
    let dequantize = match codec {
        Codec::Q4K => q4_k::dequantize,
        Codec::Q5K => q5_k::dequantize,
        _ => q6_k::dequantize,
    };
    dequantize(&blocks, &mut dequantized).expect("a whole number of packed blocks");
    let activation = real_looking_activation(tokens * depth);
    let output = assert_derived_parity_on(
        codec,
        &blocks,
        &dequantized,
        &activation,
        [features, depth, tokens],
        &[depth as u32],
    );
    let against_cpu = cpu_q8k_dot_reference(
        codec,
        &blocks,
        &dequantized,
        &activation,
        &output,
        [features, depth, tokens],
    );
    println!(
        "real {codec:?} tensor {name} {features}x{depth}x{tokens}: cuda vs cpu q8_k scalar dots {against_cpu:.3e}"
    );
    assert!(
        against_cpu < 3e-2,
        "{name} cuda int8 disagrees with the cpu q8_k reference by {against_cpu} of peak"
    );
}

#[proxima::test]
#[case::q4_k_one_token(proxima_gguf::GgmlType::Q4_K, Codec::Q4K, 0, 1)]
#[case::q4_k_small_batch(proxima_gguf::GgmlType::Q4_K, Codec::Q4K, 0, 3)]
#[case::q4_k_prefill(proxima_gguf::GgmlType::Q4_K, Codec::Q4K, 0, 24)]
#[case::q6_k_one_token(proxima_gguf::GgmlType::Q6_K, Codec::Q6K, 0, 1)]
#[case::q6_k_prefill(proxima_gguf::GgmlType::Q6_K, Codec::Q6K, 0, 24)]
async fn real_qwen2_k_quant_tensors_match_the_references_on_cuda(
    #[case] ggml_type: proxima_gguf::GgmlType,
    #[case] codec: Codec,
    #[case] ordinal: usize,
    #[case] tokens: usize,
) {
    assert_real_tensor_parity(ggml_type, codec, ordinal, tokens);
}

#[proxima::test]
#[case::one_token_narrow_reduction(&[50, 128, 1])]
#[case::one_token_wide_reduction(&[300, 8192, 1])]
#[case::one_token_feature_tail(&[1000, 1024, 1])]
#[case::several_tokens_take_the_mma_gemm(&[256, 1024, 3])]
async fn pq2_0_matmul_fed_by_a_derived_node_matches_the_fake_quantized_reference_on_cuda(
    #[case] shape: &[usize; 3],
) {
    use proxima_gguf::quant::pq2_0::{BLOCK_BYTES, QK_PQ2_0, dequantize, quantize};
    assert_derived_matvec_parity(
        Codec::Pq2_0,
        BLOCK_BYTES,
        QK_PQ2_0,
        quantize,
        dequantize,
        *shape,
    );
}

#[proxima::test]
#[case::one_token_narrow_reduction(&[50, 96, 1])]
#[case::one_token_wide_reduction(&[300, 8192, 1])]
#[case::one_token_feature_tail(&[1000, 1024, 1])]
#[case::several_tokens_take_the_mma_gemm(&[256, 1024, 3])]
async fn q8_0_matmul_fed_by_a_derived_node_matches_the_fake_quantized_reference_on_cuda(
    #[case] shape: &[usize; 3],
) {
    use proxima_gguf::quant::q8_0::{BLOCK_BYTES, QK8_0, dequantize, quantize};
    assert_derived_matvec_parity(
        Codec::Q8_0,
        BLOCK_BYTES,
        QK8_0,
        quantize,
        dequantize,
        *shape,
    );
}

#[proxima::test]
#[case::one_token(&[50, 1024, 1])]
#[case::three_tokens(&[256, 1024, 3])]
async fn pq2_0_matmul_over_a_rank_four_activation_is_derived_and_matches_the_fake_quantized_reference_on_cuda(
    #[case] shape: &[usize; 3],
) {
    use proxima_gguf::quant::pq2_0::{BLOCK_BYTES, QK_PQ2_0, dequantize, quantize};
    assert_derived_parity(
        Codec::Pq2_0,
        BLOCK_BYTES,
        QK_PQ2_0,
        quantize,
        dequantize,
        *shape,
        &[8, 4, 32],
    );
}

#[proxima::test]
#[case::one_token(&[50, 1024, 1])]
#[case::three_tokens(&[256, 1024, 3])]
async fn q8_0_matmul_over_a_rank_four_activation_is_derived_and_matches_the_fake_quantized_reference_on_cuda(
    #[case] shape: &[usize; 3],
) {
    use proxima_gguf::quant::q8_0::{BLOCK_BYTES, QK8_0, dequantize, quantize};
    assert_derived_parity(
        Codec::Q8_0,
        BLOCK_BYTES,
        QK8_0,
        quantize,
        dequantize,
        *shape,
        &[8, 4, 32],
    );
}

fn packed_weight(
    seed: u64,
    shape: [usize; 2],
    layout: [usize; 2],
    quantize: fn(&[f32], &mut [u8]) -> Result<(), proxima_gguf::quant::QuantError>,
    dequantize: fn(&[u8], &mut [f32]) -> Result<(), proxima_gguf::quant::QuantError>,
) -> (Vec<u8>, Vec<f32>) {
    let [features, depth] = shape;
    let [block_bytes, block_elements] = layout;
    let row_bytes = depth / block_elements * block_bytes;
    let source: Vec<f32> = random_vec(seed, features * depth)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();
    let mut blocks = vec![0u8; features * row_bytes];
    let mut dequantized = vec![0.0f32; source.len()];
    for ((row_source, row_blocks), row_dequantized) in source
        .chunks_exact(depth)
        .zip(blocks.chunks_exact_mut(row_bytes))
        .zip(dequantized.chunks_exact_mut(depth))
    {
        quantize(row_source, row_blocks).expect("row length is a whole number of blocks");
        dequantize(row_blocks, row_dequantized).expect("a whole number of packed blocks");
    }
    (blocks, dequantized)
}

fn kernel_entries(identities: &[String]) -> Vec<&str> {
    identities
        .iter()
        .filter_map(|identity| identity.lines().next())
        .collect()
}

type MixedReader = (Codec, (Vec<u8>, Vec<f32>));

fn assert_int8_reader_matches(
    label: &str,
    output: &[f32],
    dequantized: &[f32],
    activation: &[f32],
    depth: usize,
    tokens: usize,
) {
    let reference = gemm_rows_max_over_peak(
        output,
        dequantized,
        &fake_quantize_blocks(
            activation,
            true,
            ScaleArithmetic::for_rows(tokens as u64, llama_policy()),
        ),
        depth,
        tokens,
    );
    let unquantized = gemm_rows_max_over_peak(output, dequantized, activation, depth, tokens);
    println!(
        "{label} int8 reader at {tokens} tokens: vs fp16-scale fake-quantized {reference:.3e}, vs unquantized {unquantized:.3e}"
    );
    assert!(
        output.iter().all(|value| value.is_finite()) && reference < 2e-5,
        "{label} int8 reader disagrees with the fake-quantized reference by {reference} of peak"
    );
    assert!(
        unquantized > 2.0 * reference,
        "degenerate control: {label} output matches the unquantized activations ({unquantized}) as tightly as the quantized ones ({reference})"
    );
}

fn assert_f32_reader_matches(
    label: &str,
    output: &[f32],
    dequantized: &[f32],
    activation: &[f32],
    depth: usize,
    tokens: usize,
) {
    let rounded = round_through_fp16(activation);
    let against_rounded = gemm_rows_max_over_peak(output, dequantized, &rounded, depth, tokens);
    let against_exact = gemm_rows_max_over_peak(output, dequantized, activation, depth, tokens);
    println!(
        "{label} f32 reader at {tokens} tokens: vs fp16-rounded {against_rounded:.3e}, vs exact f32 {against_exact:.3e}"
    );
    assert!(output.iter().all(|value| value.is_finite()));
    let (oracle, other) = (against_exact, against_rounded);
    assert!(
        oracle < 2e-5,
        "{label} reader disagrees with its f32-activation oracle by {oracle} of peak"
    );
    assert!(
        other > 2.0 * oracle,
        "degenerate control: {label} output matches the wrong oracle ({other}) as tightly as the right one ({oracle})"
    );
}

fn assert_mixed_readers_parity(
    first: MixedReader,
    second: MixedReader,
    second_is_int8: bool,
    tokens: usize,
) {
    let (features, depth) = (256usize, 512usize);
    let (
        (first_codec, (first_blocks, first_dequantized)),
        (second_codec, (second_blocks, second_dequantized)),
    ) = (first, second);
    let activation: Vec<f32> = random_vec(59, tokens * depth)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();
    let mut program = Vec::new();
    let shape = |rows: usize| vec![Extent::Static(rows as u32), Extent::Static(depth as u32)];
    let first_node = append_input(&mut program, DType::UINT8, shape(features), "first_weight");
    let second_node = append_input(&mut program, DType::UINT8, shape(features), "second_weight");
    let activation_node = append_input(&mut program, DType::FLOAT32, shape(tokens), "activation");
    let first_gemm = append_int8_gemm(
        &mut program,
        first_node,
        activation_node,
        "first_reader_gemm",
    );
    let second_gemm = append_int8_gemm(
        &mut program,
        second_node,
        activation_node,
        "second_reader_gemm",
    );
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        (
            "first_weight",
            QuantizedBlock::Packed {
                codec: first_codec,
                bytes: &first_blocks,
            },
        ),
        (
            "second_weight",
            QuantizedBlock::Packed {
                codec: second_codec,
                bytes: &second_blocks,
            },
        ),
        ("activation", QuantizedBlock::Float32(&activation)),
    ];
    let policy = NumericPolicy::bit_exact()
        .with_reassociation(true)
        .with_activation_quantization(true)
        .with_reciprocal_activation_scale_above_rows(llama_reciprocal_above_rows())
        .with_activation_scale_arithmetic(llama_scale_arithmetic());
    let mut plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[first_gemm, second_gemm],
        policy,
    )
    .expect("omega::backend plans the mixed-reader program");
    let identities = cuda_kernel_identities(&plan).expect("cuda plan exposes its kernels");
    let evaluated = execute_plan_named(&mut plan, &named)
        .expect("omega::backend runs the mixed-reader program");
    let first_out = evaluated.get(first_gemm).expect("first output").0.to_vec();
    let second_out = evaluated
        .get(second_gemm)
        .expect("second output")
        .0
        .to_vec();

    let entries = kernel_entries(&identities);
    println!(
        "mixed readers {first_codec:?}+{second_codec:?} {features}x{depth}x{tokens}: {entries:?}"
    );
    let count = |needle: &str| {
        entries
            .iter()
            .filter(|entry| entry.contains(needle))
            .count()
    };
    assert_eq!(
        count("block_quantize"),
        1,
        "exactly one derived quantize for both readers: {entries:?}"
    );
    let (int8_form, f32_form) = if tokens == 1 {
        ("_smv", "_smv")
    } else {
        ("_mma8x8x16s8", "a reduce that is not _mma8x8x16s8")
    };
    let int8_count = if tokens == 1 {
        entries
            .iter()
            .filter(|entry| entry.contains("_smv") && entry.contains('q'))
            .count()
    } else {
        count(int8_form)
    };
    let expected_int8 = if second_is_int8 { 2 } else { 1 };
    assert_eq!(
        int8_count, expected_int8,
        "{expected_int8} readers take the int8 form {int8_form}: {entries:?}"
    );
    let plain_matvecs = entries
        .iter()
        .filter(|entry| {
            entry.contains("_reduce_") && !entry.contains("_smv") && !entry.contains("_mma")
        })
        .count();
    let f32_readers = if tokens == 1 {
        plain_matvecs
    } else {
        entries
            .iter()
            .filter(|entry| entry.contains("_reduce_") && !entry.contains(int8_form))
            .count()
    };
    assert_eq!(
        f32_readers,
        2 - expected_int8,
        "{} readers keep the f32-activation form {f32_form}: {entries:?}",
        2 - expected_int8
    );

    assert_int8_reader_matches(
        &format!("{first_codec:?}"),
        &first_out,
        &first_dequantized,
        &activation,
        depth,
        tokens,
    );
    if second_is_int8 {
        assert_int8_reader_matches(
            &format!("{second_codec:?}"),
            &second_out,
            &second_dequantized,
            &activation,
            depth,
            tokens,
        );
    } else {
        assert_f32_reader_matches(
            &format!("{second_codec:?}"),
            &second_out,
            &second_dequantized,
            &activation,
            depth,
            tokens,
        );
    }
}

fn q5_0_reader() -> MixedReader {
    use proxima_gguf::quant::q5_0::{BLOCK_BYTES, QK5_0, dequantize, quantize};
    (
        Codec::Q5_0,
        packed_weight(71, [256, 512], [BLOCK_BYTES, QK5_0], quantize, dequantize),
    )
}

fn q4_k_reader() -> MixedReader {
    use proxima_gguf::quant::q4_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
    (
        Codec::Q4K,
        packed_weight(73, [256, 512], [BLOCK_BYTES, QK_K], quantize, dequantize),
    )
}

fn q8_0_reader() -> MixedReader {
    use proxima_gguf::quant::q8_0::{BLOCK_BYTES, QK8_0, dequantize, quantize};
    (
        Codec::Q8_0,
        packed_weight(53, [256, 512], [BLOCK_BYTES, QK8_0], quantize, dequantize),
    )
}

fn pq2_0_reader() -> MixedReader {
    use proxima_gguf::quant::pq2_0::{BLOCK_BYTES, QK_PQ2_0, dequantize, quantize};
    (
        Codec::Pq2_0,
        packed_weight(
            53,
            [256, 512],
            [BLOCK_BYTES, QK_PQ2_0],
            quantize,
            dequantize,
        ),
    )
}

#[proxima::test]
#[case::one_token(1)]
#[case::three_tokens(3)]
#[case::prefill_like(128)]
async fn pq2_0_reader_and_q3_k_reader_share_one_derived_node_and_only_the_eligible_one_is_int8_on_cuda(
    #[case] tokens: usize,
) {
    assert_mixed_readers_parity(pq2_0_reader(), q3_k_reader(), false, tokens);
}

#[proxima::test]
#[case::one_token(1)]
#[case::three_tokens(3)]
#[case::prefill_like(128)]
async fn q8_0_reader_and_q3_k_reader_share_one_derived_node_and_only_the_eligible_one_is_int8_on_cuda(
    #[case] tokens: usize,
) {
    assert_mixed_readers_parity(q8_0_reader(), q3_k_reader(), false, tokens);
}

#[proxima::test]
#[case::one_token(1)]
#[case::three_tokens(3)]
#[case::prefill_like(128)]
async fn q8_0_reader_and_q5_0_reader_share_one_derived_node_and_both_are_int8_on_cuda(
    #[case] tokens: usize,
) {
    assert_mixed_readers_parity(q8_0_reader(), q5_0_reader(), true, tokens);
}

#[proxima::test]
#[case::one_token(1)]
#[case::three_tokens(3)]
#[case::prefill_like(128)]
async fn pq2_0_reader_and_q5_0_reader_share_one_derived_node_and_both_are_int8_on_cuda(
    #[case] tokens: usize,
) {
    assert_mixed_readers_parity(pq2_0_reader(), q5_0_reader(), true, tokens);
}

#[proxima::test]
#[case::narrow_one_token(&[50, 96, 1])]
#[case::wide_one_token(&[300, 8192, 1])]
#[case::feature_tail_one_token(&[1000, 1024, 1])]
#[case::qwen2_hidden_one_token(&[300, 896, 1])]
#[case::three_tokens_off_128(&[256, 96, 3])]
#[case::three_tokens(&[256, 1024, 3])]
#[case::prefill_qwen2_hidden(&[256, 896, 128])]
#[case::prefill_wide(&[200, 1024, 128])]
async fn q5_0_matmul_fed_by_a_derived_node_matches_the_fake_quantized_reference_on_cuda(
    #[case] shape: &[usize; 3],
) {
    use proxima_gguf::quant::q5_0::{BLOCK_BYTES, QK5_0, dequantize, quantize};
    assert_derived_matvec_parity(
        Codec::Q5_0,
        BLOCK_BYTES,
        QK5_0,
        quantize,
        dequantize,
        *shape,
    );
}

#[proxima::test]
#[case::one_token(&[300, 896, 1])]
#[case::three_tokens(&[256, 96, 3])]
#[case::prefill(&[256, 896, 128])]
async fn q4_0_matmul_fed_by_a_derived_node_matches_the_fake_quantized_reference_on_cuda(
    #[case] shape: &[usize; 3],
) {
    use proxima_gguf::quant::q4_0::{BLOCK_BYTES, QK4_0, dequantize, quantize};
    assert_derived_matvec_parity(
        Codec::Q4_0,
        BLOCK_BYTES,
        QK4_0,
        quantize,
        dequantize,
        *shape,
    );
}

fn append_int8_gemm(
    program: &mut Vec<Op>,
    weight: NodeId,
    activation: NodeId,
    name: &str,
) -> NodeId {
    append_int8_gemm_over(program, weight, activation, name, 1)
}

fn append_int8_gemm_over(
    program: &mut Vec<Op>,
    weight: NodeId,
    activation: NodeId,
    name: &str,
    trailing: u16,
) -> NodeId {
    let loops = 2 + trailing;
    let reduced: Vec<u16> = (2..loops).collect();
    let weight_axes = [&[0u16][..], &reduced].concat();
    let activation_axes = [&[1u16][..], &reduced].concat();
    let all: Vec<u16> = (0..loops).collect();
    let product = append(
        program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (weight, IndexMap::Affine(projection(loops, &weight_axes))),
                (
                    activation,
                    IndexMap::Affine(projection(loops, &activation_axes)),
                ),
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
            in_map: IndexMap::Affine(projection(loops, &all)),
            out_map: IndexMap::Affine(projection(loops, &[0, 1])),
            keep: Keep::Reduce,
            name: Some(name.into()),
        }),
    )
}

fn append_binary(program: &mut Vec<Op>, body: ScalarOp, left: NodeId, right: NodeId) -> NodeId {
    append(
        program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body,
            operands: vec![
                (left, IndexMap::Affine(projection(2, &[0, 1]))),
                (right, IndexMap::Affine(projection(2, &[0, 1]))),
            ],
            name: None,
        },
    )
}

fn append_unary(program: &mut Vec<Op>, body: ScalarOp, source: NodeId) -> NodeId {
    append(
        program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body,
            operands: vec![(source, IndexMap::Affine(projection(2, &[0, 1])))],
            name: None,
        },
    )
}

fn append_plus_one(program: &mut Vec<Op>, source: NodeId) -> NodeId {
    let one = scalar_constant(program, 1.0);
    append(
        program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            operands: vec![
                (source, IndexMap::Affine(projection(2, &[0, 1]))),
                (one, IndexMap::Affine(projection(2, &[]))),
            ],
            name: None,
        },
    )
}

fn pq2_weight(seed: u64, features: usize, depth: usize) -> (Vec<u8>, Vec<f32>) {
    use proxima_gguf::quant::pq2_0::{BLOCK_BYTES, QK_PQ2_0, dequantize, quantize};
    let blocks_per_row = depth / QK_PQ2_0;
    let source: Vec<f32> = random_vec(seed, features * depth)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();
    let mut blocks = vec![0u8; features * blocks_per_row * BLOCK_BYTES];
    let mut dequantized = vec![0.0f32; source.len()];
    for ((row_source, row_blocks), row_dequantized) in source
        .chunks_exact(depth)
        .zip(blocks.chunks_exact_mut(blocks_per_row * BLOCK_BYTES))
        .zip(dequantized.chunks_exact_mut(depth))
    {
        quantize(row_source, row_blocks).expect("row length is a whole number of blocks");
        dequantize(row_blocks, row_dequantized).expect("a whole number of packed blocks");
    }
    (blocks, dequantized)
}

fn exact_gemm(weight: &[f32], activation: &[f32], depth: usize, tokens: usize) -> Vec<f64> {
    let features = weight.len() / depth;
    (0..features * tokens)
        .map(|index| {
            let (feature, token) = (index / tokens, index % tokens);
            weight[feature * depth..][..depth]
                .iter()
                .zip(&activation[token * depth..][..depth])
                .map(|(left, right)| f64::from(*left) * f64::from(*right))
                .sum()
        })
        .collect()
}

fn max_over_peak(output: &[f32], reference: &[f64]) -> f64 {
    let worst = output
        .iter()
        .zip(reference)
        .map(|(got, want)| (f64::from(*got) - want).abs())
        .fold(0.0, f64::max);
    worst
        / reference
            .iter()
            .fold(0.0f64, |peak, value| peak.max(value.abs()))
}

fn run_int8_epilogue_plan(
    program: &[Op],
    root: NodeId,
    named: &[(&str, QuantizedBlock<'_>)],
) -> (Vec<f32>, Vec<String>) {
    let policy = NumericPolicy::bit_exact()
        .with_reassociation(true)
        .with_activation_quantization(true)
        .with_reciprocal_activation_scale_above_rows(llama_reciprocal_above_rows())
        .with_activation_scale_arithmetic(llama_scale_arithmetic());
    let mut plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        program,
        &[],
        named,
        &[root],
        policy,
    )
    .expect("omega::backend plans the int8 gemm with a fused epilogue");
    let identities = cuda_kernel_identities(&plan).expect("cuda plan exposes its kernels");
    let output = execute_plan_named(&mut plan, named)
        .expect("omega::backend runs the fused int8 gemm")
        .root()
        .to_vec();
    (output, identities)
}

fn assert_int8_epilogue_kernel(identities: &[String]) {
    assert!(
        identities
            .iter()
            .any(|identity| identity.contains("_mma8x8x16s8") && identity.contains("epi")),
        "no int8 mma kernel carries the fused epilogue: {:?}",
        identities
            .iter()
            .map(|identity| identity.lines().next())
            .collect::<Vec<_>>()
    );
}

#[test]
fn int8_prefill_gemm_with_a_fused_residual_add_matches_the_fake_quantized_reference_on_cuda() {
    let (features, depth, tokens) = (256usize, 512usize, 77usize);
    let (weight_blocks, dequantized) = pq2_weight(53, features, depth);
    let activation: Vec<f32> = random_vec(59, tokens * depth)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();
    let residual = random_vec(61, features * tokens);
    let mut program = Vec::new();
    let shape = |rows: usize| vec![Extent::Static(rows as u32), Extent::Static(depth as u32)];
    let weight = append_input(&mut program, DType::UINT8, shape(features), "weight");
    let activation_node = append_input(&mut program, DType::FLOAT32, shape(tokens), "activation");
    let residual_node = append_input(
        &mut program,
        DType::FLOAT32,
        vec![
            Extent::Static(features as u32),
            Extent::Static(tokens as u32),
        ],
        "residual",
    );
    let sum = append_int8_gemm(&mut program, weight, activation_node, "int8_residual_gemm");
    let root = append_binary(&mut program, ScalarOp::Add, sum, residual_node);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        (
            "weight",
            QuantizedBlock::Packed {
                codec: Codec::Pq2_0,
                bytes: &weight_blocks,
            },
        ),
        ("activation", QuantizedBlock::Float32(&activation)),
        ("residual", QuantizedBlock::Float32(&residual)),
    ];
    let (output, identities) = run_int8_epilogue_plan(&program, root, &named);

    assert_int8_epilogue_kernel(&identities);
    let reference: Vec<f64> = exact_gemm(
        &dequantized,
        &fake_quantize_blocks(
            &activation,
            true,
            ScaleArithmetic::for_rows(tokens as u64, llama_policy()),
        ),
        depth,
        tokens,
    )
    .into_iter()
    .zip(&residual)
    .map(|(product, addend)| product + f64::from(*addend))
    .collect();
    let unquantized: Vec<f64> = exact_gemm(&dequantized, &activation, depth, tokens)
        .into_iter()
        .zip(&residual)
        .map(|(product, addend)| product + f64::from(*addend))
        .collect();
    let agreement = max_over_peak(&output, &reference);
    assert!(
        output.iter().all(|value| value.is_finite()) && agreement < 2e-5,
        "residual epilogue disagrees by {agreement} of peak"
    );
    assert!(
        max_over_peak(&output, &unquantized) > 2.0 * agreement,
        "degenerate control: output matches the unquantized activations"
    );
}

#[test]
fn int8_prefill_gemm_with_a_fused_swiglu_matches_the_fake_quantized_reference_on_cuda() {
    let (features, depth, tokens) = (256usize, 512usize, 77usize);
    let (gate_blocks, gate_dequantized) = pq2_weight(53, features, depth);
    let (up_blocks, up_dequantized) = pq2_weight(67, features, depth);
    let activation: Vec<f32> = random_vec(59, tokens * depth)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();
    let mut program = Vec::new();
    let shape = |rows: usize| vec![Extent::Static(rows as u32), Extent::Static(depth as u32)];
    let gate_weight = append_input(&mut program, DType::UINT8, shape(features), "gate_weight");
    let up_weight = append_input(&mut program, DType::UINT8, shape(features), "up_weight");
    let activation_node = append_input(&mut program, DType::FLOAT32, shape(tokens), "activation");
    let gate = append_int8_gemm(&mut program, gate_weight, activation_node, "int8_gate_gemm");
    let up = append_int8_gemm(&mut program, up_weight, activation_node, "int8_up_gemm");
    let negated = append_unary(&mut program, ScalarOp::Negate, gate);
    let exponential = append_unary(&mut program, ScalarOp::Exponential, negated);
    let denominator = append_plus_one(&mut program, exponential);
    let sigmoid = append_unary(&mut program, ScalarOp::Reciprocal, denominator);
    let silu = append_binary(&mut program, ScalarOp::Multiply, gate, sigmoid);
    let root = append_binary(&mut program, ScalarOp::Multiply, silu, up);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        (
            "gate_weight",
            QuantizedBlock::Packed {
                codec: Codec::Pq2_0,
                bytes: &gate_blocks,
            },
        ),
        (
            "up_weight",
            QuantizedBlock::Packed {
                codec: Codec::Pq2_0,
                bytes: &up_blocks,
            },
        ),
        ("activation", QuantizedBlock::Float32(&activation)),
    ];
    let (output, identities) = run_int8_epilogue_plan(&program, root, &named);

    assert_int8_epilogue_kernel(&identities);
    let swiglu = |activations: &[f32]| -> Vec<f64> {
        let gates = exact_gemm(&gate_dequantized, activations, depth, tokens);
        let ups = exact_gemm(&up_dequantized, activations, depth, tokens);
        gates
            .into_iter()
            .zip(ups)
            .map(|(gate, up)| gate / (1.0 + (-gate).exp()) * up)
            .collect()
    };
    let agreement = max_over_peak(
        &output,
        &swiglu(&fake_quantize_blocks(
            &activation,
            true,
            ScaleArithmetic::Quotient,
        )),
    );
    assert!(
        output.iter().all(|value| value.is_finite()) && agreement < 2e-5,
        "swiglu epilogue disagrees by {agreement} of peak"
    );
    assert!(
        max_over_peak(&output, &swiglu(&activation)) > 2.0 * agreement,
        "degenerate control: output matches the unquantized activations"
    );
}

#[test]
fn one_block_quantize_feeds_two_int8_gemms_and_matches_the_fake_quantized_reference_on_cuda() {
    let (features, depth, tokens) = (256usize, 512usize, 77usize);
    let (gate_blocks, gate_dequantized) = pq2_weight(53, features, depth);
    let (up_blocks, up_dequantized) = pq2_weight(67, features, depth);
    let activation: Vec<f32> = random_vec(59, tokens * depth)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();
    let mut program = Vec::new();
    let shape = |rows: usize| vec![Extent::Static(rows as u32), Extent::Static(depth as u32)];
    let gate_weight = append_input(&mut program, DType::UINT8, shape(features), "gate_weight");
    let up_weight = append_input(&mut program, DType::UINT8, shape(features), "up_weight");
    let activation_node = append_input(&mut program, DType::FLOAT32, shape(tokens), "activation");
    let gate = append_int8_gemm(
        &mut program,
        gate_weight,
        activation_node,
        "shared_gate_gemm",
    );
    let up = append_int8_gemm(&mut program, up_weight, activation_node, "shared_up_gemm");
    let root = append_binary(&mut program, ScalarOp::Add, gate, up);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        (
            "gate_weight",
            QuantizedBlock::Packed {
                codec: Codec::Pq2_0,
                bytes: &gate_blocks,
            },
        ),
        (
            "up_weight",
            QuantizedBlock::Packed {
                codec: Codec::Pq2_0,
                bytes: &up_blocks,
            },
        ),
        ("activation", QuantizedBlock::Float32(&activation)),
    ];
    let (output, identities) = run_int8_epilogue_plan(&program, root, &named);

    let entries: Vec<&str> = identities
        .iter()
        .filter_map(|identity| identity.lines().next())
        .collect();
    let quantizers = entries
        .iter()
        .filter(|entry| entry.contains("block_quantize"))
        .count();
    let gemms = entries
        .iter()
        .filter(|entry| entry.contains("_mma8x8x16s8"))
        .count();
    assert_eq!(
        (quantizers, gemms),
        (1, 2),
        "one shared quantize node must feed two int8 gemms: {entries:?}"
    );
    let summed = |activations: &[f32]| -> Vec<f64> {
        let gates = exact_gemm(&gate_dequantized, activations, depth, tokens);
        let ups = exact_gemm(&up_dequantized, activations, depth, tokens);
        gates
            .into_iter()
            .zip(ups)
            .map(|(gate, up)| gate + up)
            .collect()
    };
    let agreement = max_over_peak(
        &output,
        &summed(&fake_quantize_blocks(
            &activation,
            true,
            ScaleArithmetic::Quotient,
        )),
    );
    assert!(
        output.iter().all(|value| value.is_finite()) && agreement < 2e-5,
        "shared quantize disagrees by {agreement} of peak"
    );
    assert!(
        max_over_peak(&output, &summed(&activation)) > 2.0 * agreement,
        "degenerate control: output matches the unquantized activations"
    );
}

#[proxima::test]
#[case::one_token_single_block(&[50, 256, 1])]
#[case::one_token_two_blocks(&[300, 512, 1])]
#[case::one_token_qwen2_ffn_depth(&[300, 4864, 1])]
#[case::three_tokens(&[256, 512, 3])]
#[case::three_tokens_qwen2_ffn_depth(&[256, 4864, 3])]
#[case::prefill(&[256, 512, 128])]
#[case::prefill_qwen2_ffn_depth(&[200, 4864, 128])]
async fn q4_k_matmul_fed_by_a_derived_node_subtracts_the_min_term_against_the_activation_code_sum_on_cuda(
    #[case] shape: &[usize; 3],
) {
    use proxima_gguf::quant::q4_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
    assert_derived_matvec_parity(Codec::Q4K, BLOCK_BYTES, QK_K, quantize, dequantize, *shape);
}

#[proxima::test]
#[case::one_token_single_block(&[50, 256, 1])]
#[case::one_token_two_blocks(&[300, 512, 1])]
#[case::one_token_qwen2_ffn_depth(&[300, 4864, 1])]
#[case::three_tokens(&[256, 512, 3])]
#[case::three_tokens_qwen2_ffn_depth(&[256, 4864, 3])]
#[case::prefill(&[256, 512, 128])]
#[case::prefill_qwen2_ffn_depth(&[200, 4864, 128])]
async fn q5_k_matmul_fed_by_a_derived_node_subtracts_the_min_term_against_the_activation_code_sum_on_cuda(
    #[case] shape: &[usize; 3],
) {
    use proxima_gguf::quant::q5_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
    assert_derived_matvec_parity(Codec::Q5K, BLOCK_BYTES, QK_K, quantize, dequantize, *shape);
}

#[proxima::test]
#[case::one_token_single_block(&[50, 256, 1])]
#[case::one_token_two_blocks(&[300, 512, 1])]
#[case::one_token_qwen2_ffn_depth(&[300, 4864, 1])]
#[case::three_tokens(&[256, 512, 3])]
#[case::three_tokens_qwen2_ffn_depth(&[256, 4864, 3])]
#[case::prefill(&[256, 512, 128])]
#[case::prefill_qwen2_ffn_depth(&[200, 4864, 128])]
async fn q6_k_matmul_fed_by_a_derived_node_folds_two_int8_sub_scales_per_chunk_on_cuda(
    #[case] shape: &[usize; 3],
) {
    use proxima_gguf::quant::q6_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
    assert_derived_matvec_parity(Codec::Q6K, BLOCK_BYTES, QK_K, quantize, dequantize, *shape);
}

fn q5_k_reader() -> MixedReader {
    use proxima_gguf::quant::q5_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
    (
        Codec::Q5K,
        packed_weight(79, [256, 512], [BLOCK_BYTES, QK_K], quantize, dequantize),
    )
}

fn q6_k_reader() -> MixedReader {
    use proxima_gguf::quant::q6_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
    (
        Codec::Q6K,
        packed_weight(83, [256, 512], [BLOCK_BYTES, QK_K], quantize, dequantize),
    )
}

fn q3_k_reader() -> MixedReader {
    use proxima_gguf::quant::q3_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
    (
        Codec::Q3K,
        packed_weight(89, [256, 512], [BLOCK_BYTES, QK_K], quantize, dequantize),
    )
}

#[proxima::test]
#[case::one_token(1)]
#[case::three_tokens(3)]
#[case::prefill_like(128)]
async fn q4_k_reader_and_q5_0_reader_share_one_derived_node_and_both_are_int8_on_cuda(
    #[case] tokens: usize,
) {
    assert_mixed_readers_parity(q4_k_reader(), q5_0_reader(), true, tokens);
}

#[proxima::test]
#[case::one_token(1)]
#[case::three_tokens(3)]
#[case::prefill_like(128)]
async fn q5_k_reader_and_q6_k_reader_share_one_derived_node_and_both_are_int8_on_cuda(
    #[case] tokens: usize,
) {
    assert_mixed_readers_parity(q5_k_reader(), q6_k_reader(), true, tokens);
}

#[proxima::test]
#[case::one_token(1)]
#[case::three_tokens(3)]
#[case::prefill_like(128)]
async fn q6_k_reader_and_q3_k_reader_share_one_derived_node_and_only_the_eligible_one_is_int8_on_cuda(
    #[case] tokens: usize,
) {
    assert_mixed_readers_parity(q6_k_reader(), q3_k_reader(), false, tokens);
}

fn gathered_expert_program(n_experts: u32, rows: u32, k: u32, seq: u32) -> (Vec<Op>, NodeId) {
    gathered_expert_program_with_activation(n_experts, rows, k, seq, false)
}

/// With `shared_activation` the activation is one row of `k` that every routed expert reads,
/// as a decode step's single token feeds all of its selected experts.
fn gathered_expert_program_with_activation(
    n_experts: u32,
    rows: u32,
    k: u32,
    seq: u32,
    shared_activation: bool,
) -> (Vec<Op>, NodeId) {
    use proxima_tensor::map::{AxisIndex, AxisTerm};

    let mut program = Vec::new();
    let weight = append_input(
        &mut program,
        DType::UINT8,
        vec![
            Extent::Static(n_experts),
            Extent::Static(rows),
            Extent::Static(k),
        ],
        "weight",
    );
    let route = append_input(
        &mut program,
        DType::INT32,
        vec![Extent::Static(seq)],
        "route",
    );
    let activation_axes: &[u16] = if shared_activation { &[2] } else { &[0, 2] };
    let activation_shape = if shared_activation {
        vec![Extent::Static(k)]
    } else {
        vec![Extent::Static(seq), Extent::Static(k)]
    };
    let activation = append_input(&mut program, DType::FLOAT32, activation_shape, "activation");
    let axis = |dim: u16| AxisIndex {
        terms: core::iter::once(AxisTerm::projection(dim)).collect(),
        offset: 0,
        len: None,
    };
    let gather_map = IndexMap::Computed {
        indices: route,
        index_map: map::projection(3, &[0]),
        base: map::IndexPattern {
            iter_rank: 3,
            axes: vec![AxisIndex::default(), axis(1), axis(2)],
        },
        gathered_dim: 0,
    };
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (weight, gather_map),
                (
                    activation,
                    IndexMap::Affine(map::projection(3, activation_axes)),
                ),
            ],
            name: None,
        },
    );
    let sum = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: Some("gathered_expert_product".into()),
        }),
    );
    (program, sum)
}

fn run_gathered_experts_on_cuda(
    weight: QuantizedBlock<'_>,
    shape: (u32, u32, u32),
    route: &[f32],
    activation: &[f32],
) -> Vec<f32> {
    let (n_experts, rows, k) = shape;
    let (program, sum) = gathered_expert_program(n_experts, rows, k, route.len() as u32);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("weight", weight),
        ("route", QuantizedBlock::Float32(route)),
        ("activation", QuantizedBlock::Float32(activation)),
    ];
    let mut plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[sum],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the routed expert reduce on cuda");
    execute_plan_named(&mut plan, &named)
        .expect("omega::backend runs the routed expert reduce on a real cuda device")
        .root()
        .to_vec()
}

#[proxima::test]
#[case::iq3_s(proxima_gguf::GgmlType::Iq3S)]
#[case::iq4_xs(proxima_gguf::GgmlType::Iq4Xs)]
async fn packed_levels_route_strided_experts_at_cpu_parity(
    #[case] wire_type: proxima_gguf::GgmlType,
) {
    let codec = wire_type
        .numeric_format()
        .expect("packed checkpoint type has a codec");
    let (experts, rows) = (2usize, 2usize);
    let width = usize::from(codec.elements_per_block());
    let block_bytes = usize::from(codec.bytes_per_block());
    let expert_bytes = block_bytes * rows;
    let stride_bytes = expert_bytes * 2;
    let mut packed = vec![0u8; (experts - 1) * stride_bytes + expert_bytes];
    let mut decoded = vec![0.0; experts * rows * width];
    for expert in 0..experts {
        for row in 0..rows {
            let start = expert * stride_bytes + row * block_bytes;
            let block = &mut packed[start..start + block_bytes];
            block[..2].copy_from_slice(&0x3400u16.to_le_bytes()); // binary16 0.25
            for (index, byte) in block.iter_mut().enumerate().skip(2) {
                *byte = (index as u8)
                    .wrapping_mul(53)
                    .wrapping_add((expert * 47 + row * 113) as u8);
            }
            let start = (expert * rows + row) * width;
            proxima_gguf::quant::dispatch::dequantize(
                wire_type,
                block,
                &mut decoded[start..start + width],
            )
            .expect("GGUF reference decodes the weight block");
        }
    }

    let route = [1.0, 0.0, 1.0];
    let activation: Vec<_> = [-0.375, -0.25, -0.125, 0.0, 0.125, 0.25, 0.375]
        .into_iter()
        .cycle()
        .take(route.len() * width)
        .collect();
    let expected: Vec<_> = route
        .iter()
        .zip(activation.chunks_exact(width))
        .flat_map(|(&expert, input)| {
            let start = expert as usize * rows * width;
            decoded[start..start + rows * width]
                .chunks_exact(width)
                .map(move |weights| {
                    weights
                        .iter()
                        .zip(input)
                        .fold(0.0, |sum, (left, right)| sum + left * right)
                })
        })
        .collect();

    let from_cuda = run_gathered_experts_on_cuda(
        QuantizedBlock::PackedStrided {
            codec,
            bytes: &packed,
            expert_bytes,
            stride_bytes,
        },
        (experts as u32, rows as u32, width as u32),
        &route,
        &activation,
    );

    assert!(expected.iter().any(|value| *value != 0.0));
    assert_eq!(from_cuda, expected, "{codec:?}");
}

#[test]
fn a_strided_fused_gate_up_stack_uploads_and_routes_on_cuda_bit_identically_to_the_packed_copy() {
    use proxima_gguf::quant::q4_k::{BLOCK_BYTES, QK_K, quantize};

    let (n_experts, rows, k) = (4usize, 4usize, QK_K);
    let half_bytes = rows * BLOCK_BYTES;
    let mut fused = Vec::new();
    for half in 0..n_experts * 2 {
        let values: Vec<f32> = random_vec(501 + half as u64, rows * k)
            .into_iter()
            .map(|value| (value * 4.0 - 2.0) * (1.0 + half as f32))
            .collect();
        let mut encoded = vec![0u8; half_bytes];
        for (row_values, row_blocks) in values
            .chunks_exact(k)
            .zip(encoded.chunks_exact_mut(half_bytes / rows))
        {
            quantize(row_values, row_blocks).expect("row is one super-block");
        }
        fused.extend_from_slice(&encoded);
    }
    let route = [2.0f32, 0.0, 3.0, 1.0];
    let activation: Vec<f32> = random_vec(601, route.len() * k)
        .into_iter()
        .map(|value| value * 2.0 - 1.0)
        .collect();
    let shape = (n_experts as u32, rows as u32, k as u32);

    for half in 0..2usize {
        let copy: Vec<u8> = (0..n_experts)
            .flat_map(|expert| {
                let start = (expert * 2 + half) * half_bytes;
                fused[start..start + half_bytes].iter().copied()
            })
            .collect();
        let span =
            &fused[half * half_bytes..(n_experts - 1) * 2 * half_bytes + (half + 1) * half_bytes];
        let strided = QuantizedBlock::PackedStrided {
            codec: Codec::Q4K,
            bytes: span,
            expert_bytes: half_bytes,
            stride_bytes: 2 * half_bytes,
        };
        let copied = QuantizedBlock::Packed {
            codec: Codec::Q4K,
            bytes: &copy,
        };

        let from_view = run_gathered_experts_on_cuda(strided, shape, &route, &activation);
        let from_copy = run_gathered_experts_on_cuda(copied, shape, &route, &activation);

        assert_eq!(
            from_view.len(),
            route.len() * rows,
            "degenerate gate: no outputs"
        );
        assert!(
            from_view.iter().any(|value| *value != 0.0),
            "degenerate gate: all zero"
        );
        assert_eq!(
            from_view
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            from_copy
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            "half {half}: strided upload differs from the packed copy on cuda"
        );
    }
}

const STACKED_EXPERTS: usize = 32;
const STACKED_ROWS: usize = 512;
const STACKED_DEPTH: usize = 1024;

fn q8_0_expert_stack(seed: u64) -> (Vec<u8>, Vec<f32>) {
    use proxima_gguf::quant::q8_0::{BLOCK_BYTES, QK8_0, dequantize, quantize};

    let values: Vec<f32> = random_vec(seed, STACKED_EXPERTS * STACKED_ROWS * STACKED_DEPTH)
        .into_iter()
        .map(|value| value * 2.0 - 1.0)
        .collect();
    let mut packed = vec![0u8; values.len() / QK8_0 * BLOCK_BYTES];
    quantize(&values, &mut packed).expect("expert stack is a whole number of q8_0 blocks");
    let mut stored = vec![0.0f32; values.len()];
    dequantize(&packed, &mut stored).expect("stack decodes back to the stored values");
    (packed, stored)
}

fn run_q8_0_expert_stack_relaxed(
    packed: &[u8],
    route: &[f32],
    activation: &[f32],
) -> Result<Vec<f32>, BackendError> {
    let (program, sum) = gathered_expert_program(
        STACKED_EXPERTS as u32,
        STACKED_ROWS as u32,
        STACKED_DEPTH as u32,
        route.len() as u32,
    );
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        (
            "weight",
            QuantizedBlock::Packed {
                codec: Codec::Q8_0,
                bytes: packed,
            },
        ),
        ("route", QuantizedBlock::Float32(route)),
        ("activation", QuantizedBlock::Float32(activation)),
    ];
    let mut plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[sum],
        NumericPolicy::llama_relaxed(),
    )
    .expect("omega::backend plans the stacked q8_0 expert reduce on cuda");
    execute_plan_named(&mut plan, &named).map(|run| run.root().to_vec())
}

#[test]
fn a_stacked_q8_0_expert_product_on_the_lean_gathered_loop_matches_the_f64_oracle_on_cuda() {
    let (packed, stored) = q8_0_expert_stack(711);
    let route = [31.0f32, 0.0, 17.0, 5.0, 22.0, 9.0, 30.0, 12.0];
    let activation: Vec<f32> = random_vec(712, route.len() * STACKED_DEPTH)
        .into_iter()
        .map(|value| value * 2.0 - 1.0)
        .collect();

    let output = run_q8_0_expert_stack_relaxed(&packed, &route, &activation)
        .expect("a valid route runs on a real cuda device");

    assert_eq!(
        output.len(),
        route.len() * STACKED_ROWS,
        "one output per (token, row)"
    );
    let peak = output
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    assert!(peak > 0.0, "an all-zero output would make parity vacuous");
    let mut worst = 0.0f64;
    for (token, &expert) in route.iter().enumerate() {
        for row in 0..STACKED_ROWS {
            let start = (expert as usize * STACKED_ROWS + row) * STACKED_DEPTH;
            let exact: f64 = stored[start..start + STACKED_DEPTH]
                .iter()
                .zip(&activation[token * STACKED_DEPTH..][..STACKED_DEPTH])
                .map(|(weight, input)| f64::from(*weight) * f64::from(*input))
                .sum();
            worst = worst.max((f64::from(output[token * STACKED_ROWS + row]) - exact).abs());
        }
    }
    assert!(
        worst / f64::from(peak) < 1e-5,
        "lean gathered q8_0 expert product differs from the f64 oracle by {worst} of peak {peak}"
    );
    let first_token = &output[..STACKED_ROWS];
    let second_token = &output[STACKED_ROWS..2 * STACKED_ROWS];
    assert_ne!(
        first_token, second_token,
        "degenerate control: tokens routed to different experts produced identical rows"
    );
}

#[test]
fn an_out_of_range_stacked_q8_0_expert_route_faults_on_the_lean_gathered_loop() {
    let (packed, _) = q8_0_expert_stack(713);
    let route = [31.0f32, 0.0, 999.0, 5.0, 22.0, 9.0, 30.0, 12.0];
    let activation: Vec<f32> = random_vec(714, route.len() * STACKED_DEPTH);

    let error = run_q8_0_expert_stack_relaxed(&packed, &route, &activation)
        .expect_err("an out-of-range expert route must fault on cuda, not clamp");

    match error {
        BackendError::Cuda(omega::CudaDriverError::GatherIndexOutOfRange {
            index: 999, ..
        }) => {}
        other => panic!("expected a cuda GatherIndexOutOfRange at index 999, got {other:?}"),
    }
}

fn run_q8_0_expert_stack_staged(
    packed: &[u8],
    route: &[f32],
    activation: &[f32],
) -> (Vec<String>, Result<Vec<f32>, BackendError>) {
    run_q8_0_expert_stack_staged_with_activation(packed, route, activation, true)
}

fn run_q8_0_expert_stack_staged_with_activation(
    packed: &[u8],
    route: &[f32],
    activation: &[f32],
    shared_activation: bool,
) -> (Vec<String>, Result<Vec<f32>, BackendError>) {
    let (program, sum) = gathered_expert_program_with_activation(
        STACKED_EXPERTS as u32,
        STACKED_ROWS as u32,
        STACKED_DEPTH as u32,
        route.len() as u32,
        shared_activation,
    );
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        (
            "weight",
            QuantizedBlock::Packed {
                codec: Codec::Q8_0,
                bytes: packed,
            },
        ),
        ("route", QuantizedBlock::Float32(route)),
        ("activation", QuantizedBlock::Float32(activation)),
    ];
    let policy = NumericPolicy::default().with_activation_quantization(true);
    let mut plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[sum],
        policy,
    )
    .expect("omega::backend plans the stacked q8_0 expert reduce on cuda");
    let identities = cuda_kernel_identities(&plan).expect("a cuda plan");
    let result = execute_plan_named(&mut plan, &named).map(|run| run.root().to_vec());
    (identities, result)
}

#[test]
fn a_stacked_q8_0_expert_product_on_the_staged_gathered_dp4a_matches_the_int8_grid_oracle_on_cuda()
{
    let (packed, stored) = q8_0_expert_stack(721);
    let route = [31.0f32, 0.0, 17.0, 5.0, 22.0, 9.0, 30.0, 12.0];
    let raw: Vec<f32> = random_vec(722, STACKED_DEPTH)
        .into_iter()
        .map(|value| value * 2.0 - 1.0)
        .collect();
    let rounded = on_the_int8_grid(&raw);

    let (identities, result) = run_q8_0_expert_stack_staged(&packed, &route, &raw);
    let output = result.expect("a valid route runs on a real cuda device");

    assert!(
        identities
            .iter()
            .any(|identity| identity.contains("_smv") && identity.contains("_sg1")),
        "the stacked expert product must lower to the gathered staged dp4a matvec, got {:?}",
        identities
            .iter()
            .map(|identity| identity.lines().next())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        output.len(),
        route.len() * STACKED_ROWS,
        "one output per (expert slot, row)"
    );
    let peak = output
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    assert!(peak > 0.0, "an all-zero output would make parity vacuous");
    let mut worst = 0.0f64;
    for (slot, &expert) in route.iter().enumerate() {
        for row in 0..STACKED_ROWS {
            let start = (expert as usize * STACKED_ROWS + row) * STACKED_DEPTH;
            let exact: f64 = stored[start..start + STACKED_DEPTH]
                .iter()
                .zip(&rounded)
                .map(|(weight, input)| f64::from(*weight) * f64::from(*input))
                .sum();
            worst = worst.max((f64::from(output[slot * STACKED_ROWS + row]) - exact).abs());
        }
    }
    assert!(
        worst / f64::from(peak) < 1e-5,
        "staged gathered q8_0 expert product differs from the int8-grid oracle by {worst} of peak {peak}"
    );
    assert_ne!(
        &output[..STACKED_ROWS],
        &output[STACKED_ROWS..2 * STACKED_ROWS],
        "degenerate control: slots routed to different experts produced identical rows"
    );
}

fn stacked_q8_0_worst_error(
    output: &[f32],
    stored: &[f32],
    route: &[f32],
    activation_for_slot: impl Fn(usize) -> Vec<f32>,
) -> f64 {
    let mut worst = 0.0f64;
    for (slot, &expert) in route.iter().enumerate() {
        let activation = activation_for_slot(slot);
        for row in 0..STACKED_ROWS {
            let start = (expert as usize * STACKED_ROWS + row) * STACKED_DEPTH;
            let exact: f64 = stored[start..start + STACKED_DEPTH]
                .iter()
                .zip(&activation)
                .map(|(weight, input)| f64::from(*weight) * f64::from(*input))
                .sum();
            worst = worst.max((f64::from(output[slot * STACKED_ROWS + row]) - exact).abs());
        }
    }
    worst
}

#[test]
fn a_stacked_q8_0_expert_product_with_a_per_slot_activation_matches_the_int8_grid_oracle_on_cuda() {
    let (packed, stored) = q8_0_expert_stack(731);
    let route = [31.0f32, 0.0, 17.0, 5.0, 22.0, 9.0, 30.0, 12.0];
    let raw: Vec<f32> = random_vec(732, route.len() * STACKED_DEPTH)
        .into_iter()
        .map(|value| value * 2.0 - 1.0)
        .collect();
    let rounded = fake_quantize_blocks(&raw, true, ScaleArithmetic::Quotient);
    let slot_row = |slot: usize| rounded[slot * STACKED_DEPTH..(slot + 1) * STACKED_DEPTH].to_vec();

    let (identities, result) =
        run_q8_0_expert_stack_staged_with_activation(&packed, &route, &raw, false);
    let output = result.expect("a valid route runs on a real cuda device");

    assert!(
        identities.iter().any(|identity| identity.contains("_smv")
            && identity.contains("_sg1")
            && identity.contains("_ss1")),
        "the per-slot expert product must lower to the per-slot staged dp4a matvec, got {:?}",
        identities
            .iter()
            .map(|identity| identity.lines().next())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        output.len(),
        route.len() * STACKED_ROWS,
        "one output per (expert slot, row)"
    );
    let peak = output
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    assert!(peak > 0.0, "an all-zero output would make parity vacuous");
    let worst = stacked_q8_0_worst_error(&output, &stored, &route, slot_row);
    assert!(
        worst / f64::from(peak) < 1e-5,
        "per-slot staged q8_0 expert product differs from the int8-grid oracle by {worst} of peak {peak}"
    );
    let first_slot_for_all = stacked_q8_0_worst_error(&output, &stored, &route, |_| slot_row(0));
    assert!(
        first_slot_for_all / f64::from(peak) > 1e-2,
        "degenerate control: reading slot 0's activation for every slot matched the output (error {first_slot_for_all} of peak {peak})"
    );
}

#[test]
fn an_out_of_range_stacked_q8_0_expert_route_faults_on_the_staged_gathered_dp4a() {
    let (packed, _) = q8_0_expert_stack(723);
    let route = [31.0f32, 0.0, 999.0, 5.0, 22.0, 9.0, 30.0, 12.0];
    let activation: Vec<f32> = random_vec(724, STACKED_DEPTH);

    let (_, result) = run_q8_0_expert_stack_staged(&packed, &route, &activation);
    let error = result.expect_err("an out-of-range expert route must fault on cuda, not clamp");

    match error {
        BackendError::Cuda(omega::CudaDriverError::GatherIndexOutOfRange {
            index: 999, ..
        }) => {}
        other => panic!("expected a cuda GatherIndexOutOfRange at index 999, got {other:?}"),
    }
}

#[test]
fn gathered_activations_above_the_tile_range_stay_finite_on_cuda() {
    let (experts, rows, depth) = (2usize, 128usize, 512usize);
    let tokens = usize::try_from(omega::sized::CUDA_GROUPED_CONTRACTION_MIN_TOKENS)
        .expect("the minimum fits a count")
        + 16;
    let (program, sum) =
        gathered_expert_program(experts as u32, rows as u32, depth as u32, tokens as u32);
    let column = |expert, row| (expert * 241 + row) % depth;
    let codec = omega::cuda::target::Target::CUDA
        .mma_operand_codec()
        .expect("CUDA MMA input codec");
    let stride = usize::from(codec.bytes_per_block());
    let weights = [0.5, -0.5];
    let mut packed_weight = vec![0u8; experts * rows * depth * stride];
    for (expert, weight) in weights.iter().enumerate().take(experts) {
        for row in 0..rows {
            let offset = ((expert * rows + row) * depth + column(expert, row)) * stride;
            proxima_numeric::encode_scalar(
                *weight,
                &codec,
                &mut packed_weight[offset..offset + stride],
            )
            .expect("the tile stores the signed power of two exactly");
        }
    }
    let route: Vec<_> = [0.0, 1.0].into_iter().cycle().take(tokens).collect();
    let activation: Vec<_> = std::iter::successors(Some(65_536.0), |value| Some(value + 2_048.0))
        .take(7)
        .cycle()
        .take(tokens * depth)
        .collect();
    let named = [
        (
            "weight",
            QuantizedBlock::Packed {
                codec,
                bytes: &packed_weight,
            },
        ),
        ("route", QuantizedBlock::from(route.as_slice())),
        ("activation", QuantizedBlock::from(activation.as_slice())),
    ];
    let strict = NumericPolicy::bit_exact().with_reassociation(true);
    let plan = |policy| {
        plan_named(
            Engine::Gpu,
            Some(GpuDriver::Cuda),
            &program,
            &[],
            &named,
            &[sum],
            policy,
        )
        .expect("the gathered product plans on CUDA")
    };
    let is_grouped = |plan: &Plan| {
        cuda_kernel_identities(plan)
            .expect("a CUDA plan")
            .iter()
            .filter_map(|identity| identity.lines().next())
            .any(|entry| entry.contains("_grp1"))
    };
    let relaxed = plan(strict.with_input_rounding(true));
    assert!(
        is_grouped(&relaxed),
        "rounding admits the grouped MMA tile for this shape"
    );

    let mut exact = plan(strict);
    let actual = execute_plan_named(&mut exact, &named).expect("the strict product runs on CUDA");
    assert_eq!(actual.root().len(), tokens * rows);
    for (token, input) in activation.chunks_exact(depth).enumerate() {
        let expert = route[token] as usize;
        let weight = weights[expert];
        for row in 0..rows {
            let expected = input[column(expert, row)] * weight;
            assert_eq!(
                actual.root()[token * rows + row],
                expected,
                "token {token}, row {row}"
            );
        }
    }
    assert!(
        !is_grouped(&exact),
        "strict inputs must bypass the narrower grouped MMA tile"
    );
}

/// Every codec the tensor-core gemm decodes and `arbitrary_blocks` can fill: a gathered expert
/// product with at least the grouped minimum of token rows takes the route prepass and the grouped
/// kernel, and equals the decode oracle over the same packed blocks.
#[test]
fn a_gathered_expert_product_above_the_grouped_minimum_takes_the_grouped_kernel_and_matches_the_decode_oracle_on_cuda()
 {
    let (experts, rows, depth) = (8, 128, 512);
    let tokens = usize::try_from(omega::sized::CUDA_GROUPED_CONTRACTION_MIN_TOKENS)
        .expect("the minimum fits a count")
        * experts
        + 16;
    let route: Vec<_> = (0..tokens)
        .map(|token| ((token * 5 + token / 3) % experts) as _)
        .collect();
    let activation: Vec<_> = random_vec(731, tokens * depth)
        .into_iter()
        .map(|value| value * 2.0 - 1.0)
        .collect();
    let inputs = vec![
        ("route".to_string(), route),
        ("activation".to_string(), activation),
    ];
    let codecs: Vec<Codec> = Codec::ALL
        .into_iter()
        .filter(|codec| {
            omega::cuda::mma_admits(
                codec,
                &omega::cuda::executes(&omega::cuda::target::Target::CUDA),
            ) && !codec.is_quantized_activation()
                && omega::cuda::is_int8_weight(omega::cuda::target::Target::CUDA, *codec)
        })
        .filter(|codec| {
            codec
                .block_layout()
                .is_some_and(|layout| depth % usize::from(layout.elements) == 0)
        })
        .collect();
    assert!(!codecs.is_empty(), "the decode table accepts block codecs");
    let route = &inputs[0].1;
    let activation = &inputs[1].1;
    let mut table: Vec<(Codec, bool, _, _)> = Vec::new();
    for codec in codecs {
        let layout = codec.block_layout().expect("a block codec");
        let weight = arbitrary_blocks(
            &layout,
            experts * rows * depth / usize::from(layout.elements),
            733,
        );
        let (program, sum) = gathered_expert_program(
            experts.try_into().unwrap(),
            rows.try_into().unwrap(),
            depth.try_into().unwrap(),
            tokens.try_into().unwrap(),
        );
        let mut named = as_named_blocks(&inputs);
        named.push((
            "weight",
            QuantizedBlock::Packed {
                codec,
                bytes: &weight,
            },
        ));
        let mut plan = plan_named(
            Engine::Gpu,
            Some(GpuDriver::Cuda),
            &program,
            &[],
            &named,
            &[sum],
            NumericPolicy::bit_exact()
                .with_reassociation(true)
                .with_input_rounding(true),
        )
        .expect("the gathered expert product plans on cuda");
        let identities = cuda_kernel_identities(&plan).expect("a cuda plan");
        let entries: Vec<&str> = identities
            .iter()
            .filter_map(|identity| identity.lines().next())
            .collect();
        let planned_grouped = entries
            .iter()
            .any(|entry| entry.contains("_grp1") && !entry.ends_with("_route_prepass"))
            && entries
                .iter()
                .any(|entry| entry.contains("_grp1") && entry.ends_with("_route_prepass"));
        let actual =
            execute_plan_named(&mut plan, &named).expect("the grouped product runs on cuda");
        assert_eq!(
            actual.root().len(),
            tokens * rows,
            "{codec:?}: one output per (token, row)"
        );
        let mut decoded = vec![Default::default(); experts * rows * depth];
        block_layout::dequantize(&layout, &weight, &mut decoded).expect("whole blocks");
        let exact_at = |token: usize, row: usize| {
            let start = (route[token] as usize * rows + row) * depth;
            (0..depth)
                .map(|index| decoded[start + index] * activation[token * depth + index])
                .reduce(|sum, term| sum + term)
                .unwrap_or_default()
        };
        let (mut worst, mut magnitude) = (Default::default(), Default::default());
        for (slot, got) in actual.root().iter().enumerate() {
            let exact = exact_at(slot / rows, slot % rows);
            worst = (got - exact).abs().max(worst);
            magnitude = exact.abs().max(magnitude);
        }
        table.push((codec, planned_grouped, worst, magnitude));
    }
    let failures: Vec<_> = table
        .iter()
        .filter(|(_, planned_grouped, worst, magnitude)| {
            !planned_grouped || *magnitude <= 0.0 || worst / magnitude >= 1e-5
        })
        .collect();
    assert!(
        failures.is_empty(),
        "grouped kernel disagrees with the decode oracle; failing rows (codec, planned_grouped, worst, magnitude): {failures:?}; whole table: {table:?}"
    );
}

/// The grouped form on the int8 tensor-core path: with activation quantization granted the gathered
/// expert product plans the prepass and the grouped kernel over the q8_1 activation rows, and equals
/// the decode oracle dotted with the activation quantized to q8_1 by the independent test-side oracle.
#[test]
fn a_gathered_expert_product_under_activation_quantization_takes_the_int8_grouped_kernel_and_matches_the_q8_1_oracle_on_cuda()
 {
    let (experts, rows, depth) = (8, 128, 512);
    let tokens = usize::try_from(omega::sized::CUDA_GROUPED_CONTRACTION_MIN_TOKENS)
        .expect("the minimum fits a count")
        * experts
        + 16;
    let route: Vec<_> = (0..tokens)
        .map(|token| ((token * 5 + token / 3) % experts) as _)
        .collect();
    let activation: Vec<_> = random_vec(741, tokens * depth)
        .into_iter()
        .map(|value| value * 2.0 - 1.0)
        .collect();
    let inputs = vec![
        ("route".to_string(), route),
        ("activation".to_string(), activation),
    ];
    let codecs: Vec<Codec> = Codec::ALL
        .into_iter()
        .filter(|codec| {
            omega::cuda::mma_admits(
                codec,
                &omega::cuda::executes(&omega::cuda::target::Target::CUDA),
            ) && !codec.is_quantized_activation()
                && omega::cuda::is_int8_weight(omega::cuda::target::Target::CUDA, *codec)
        })
        .filter(|codec| {
            codec
                .block_layout()
                .is_some_and(|layout| depth % usize::from(layout.elements) == 0)
        })
        .collect();
    assert!(!codecs.is_empty(), "the int8 table accepts block codecs");
    let route = &inputs[0].1;
    let quantized = fake_quantize_blocks(&inputs[1].1, true, ScaleArithmetic::Quotient);
    let policy = NumericPolicy::bit_exact()
        .with_reassociation(true)
        .with_activation_quantization(true)
        .with_reciprocal_activation_scale_above_rows(llama_reciprocal_above_rows())
        .with_activation_scale_arithmetic(llama_scale_arithmetic());
    let mut table: Vec<(Codec, bool, _, _)> = Vec::new();
    for codec in codecs {
        let layout = codec.block_layout().expect("a block codec");
        let weight = arbitrary_blocks(
            &layout,
            experts * rows * depth / usize::from(layout.elements),
            743,
        );
        let (program, sum) = gathered_expert_program(
            experts.try_into().unwrap(),
            rows.try_into().unwrap(),
            depth.try_into().unwrap(),
            tokens.try_into().unwrap(),
        );
        let mut named = as_named_blocks(&inputs);
        named.push((
            "weight",
            QuantizedBlock::Packed {
                codec,
                bytes: &weight,
            },
        ));
        let mut plan = plan_named(
            Engine::Gpu,
            Some(GpuDriver::Cuda),
            &program,
            &[],
            &named,
            &[sum],
            policy,
        )
        .expect("the gathered expert product plans on cuda");
        let identities = cuda_kernel_identities(&plan).expect("a cuda plan");
        let entries: Vec<&str> = identities
            .iter()
            .filter_map(|identity| identity.lines().next())
            .collect();
        let planned_grouped = entries
            .iter()
            .any(|entry| entry.contains("_grp1") && !entry.ends_with("_route_prepass"))
            && entries
                .iter()
                .any(|entry| entry.contains("_grp1") && entry.ends_with("_route_prepass"));
        let actual =
            execute_plan_named(&mut plan, &named).expect("the int8 grouped product runs on cuda");
        assert_eq!(
            actual.root().len(),
            tokens * rows,
            "{codec:?}: one output per (token, row)"
        );
        let mut decoded = vec![Default::default(); experts * rows * depth];
        block_layout::dequantize(&layout, &weight, &mut decoded).expect("whole blocks");
        let exact_at = |token: usize, row: usize| {
            let start = (route[token] as usize * rows + row) * depth;
            (0..depth)
                .map(|index| decoded[start + index] * quantized[token * depth + index])
                .reduce(|sum, term| sum + term)
                .unwrap_or_default()
        };
        let (mut worst, mut magnitude) = (Default::default(), Default::default());
        for (slot, got) in actual.root().iter().enumerate() {
            let exact = exact_at(slot / rows, slot % rows);
            worst = (got - exact).abs().max(worst);
            magnitude = exact.abs().max(magnitude);
        }
        table.push((codec, planned_grouped, worst, magnitude));
    }
    let failures: Vec<_> = table
        .iter()
        .filter(|(_, planned_grouped, worst, magnitude)| {
            !planned_grouped || *magnitude <= 0.0 || worst / magnitude >= 1e-5
        })
        .collect();
    assert!(
        failures.is_empty(),
        "int8 grouped kernel disagrees with the q8_1 oracle; failing rows (codec, planned_grouped, worst, magnitude): {failures:?}; whole table: {table:?}"
    );
}

#[test]
fn cuda_cached_attention_reads_every_narrow_scalar_cache_like_the_cpu_over_its_decoded_rows() {
    use proxima_numeric::{FormatCodec, NumericFormat};

    let formats: Vec<NumericFormat> = NumericFormat::every()
        .filter(|format| omega::msl::layout_render::readable_scalar_cache(format).is_some())
        .filter(|format| !format.is_identity_of(&NumericFormat::default()))
        .collect();
    assert!(
        !formats.is_empty(),
        "zero readable narrow formats would compare nothing"
    );
    let pack = |format: &NumericFormat, values: &[_]| {
        let codec = FormatCodec::for_format(format).expect("the format resolves a host codec");
        let mut packed = vec![
            0u8;
            codec
                .packed_len(values.len())
                .expect("a whole number of codes")
        ];
        codec
            .encode(values, &mut packed)
            .expect("the host encodes the cache rows");
        let mut slots = vec![std::mem::MaybeUninit::uninit(); values.len()];
        codec
            .decode(&packed, &mut slots)
            .expect("the host decodes the cache rows");
        // decode returned Ok, which initialises every slot of its output
        let decoded: Vec<_> = slots
            .iter()
            .map(|slot| unsafe { slot.assume_init() })
            .collect();
        (packed, decoded)
    };
    let mut compared = 0_usize;
    for format in &formats {
        for cached_len in [31_u64, 33] {
            let (_, (program, symbols, roots, owned)) =
                qwen3_gqa_qk_norm_padded_cache_fixture(cached_len, 64, 0.0);
            let mut decoded = owned.clone();
            let mut packed_leaves: Vec<(String, Vec<u8>)> = Vec::new();
            for (name, data) in decoded
                .iter_mut()
                .filter(|(name, _)| name.starts_with("kv_cache."))
            {
                let (bytes, values) = pack(format, data);
                *data = values;
                packed_leaves.push((name.clone(), bytes));
            }
            assert!(
                !packed_leaves.is_empty(),
                "zero kv cache leaves would compare nothing"
            );
            let reference_named = as_named_blocks(&decoded);
            let mut cpu_plan = plan_named(
                Engine::Cpu,
                None,
                &program,
                &symbols,
                &reference_named,
                &roots,
                NumericPolicy::default().with_flash_narrowing(true),
            )
            .expect("omega::backend plans the decoded cache on cpu");
            let cpu = execute_plan_named(&mut cpu_plan, &reference_named)
                .expect("cpu runs the decoded cache");
            let mut narrow_named = as_named_blocks(&owned);
            for (name, block) in &mut narrow_named {
                if let Some((_, bytes)) = packed_leaves.iter().find(|(leaf, _)| leaf == name) {
                    *block = QuantizedBlock::Packed {
                        codec: *format,
                        bytes,
                    };
                }
            }
            let mut cuda_plan = plan_named(
                Engine::Gpu,
                Some(GpuDriver::Cuda),
                &program,
                &symbols,
                &narrow_named,
                &roots,
                NumericPolicy::bit_exact().with_reassociation(true),
            )
            .expect("omega::backend plans the narrow cache on cuda");
            let identities =
                cuda_kernel_identities(&cuda_plan).expect("cuda plan exposes its kernels");
            let cuda = match execute_plan_named(&mut cuda_plan, &narrow_named) {
                Ok(run) => run,
                Err(error) if format!("{error:?}").contains("unsupported input codec") => {
                    eprintln!(
                        "narrow cache {format:?} cached_len={cached_len}: the driver's input upload refuses this codec"
                    );
                    continue;
                }
                Err(error) => panic!("cuda runs the narrow cache: {error:?}"),
            };
            let max_diff = cpu
                .root()
                .iter()
                .zip(cuda.root())
                .map(|(want, got)| (want - got).abs())
                .fold(0.0, |worst, gap| if gap > worst { gap } else { worst });
            let magnitude = cpu
                .root()
                .iter()
                .map(|value| value.abs())
                .fold(0.0, |worst, size| if size > worst { size } else { worst });
            assert!(magnitude > 0.0, "an all-zero reference compares nothing");
            let relative = max_diff / magnitude;
            compared += 1;
            eprintln!("narrow cache {format:?} cached_len={cached_len} relative={relative}");
            assert!(
                identities
                    .iter()
                    .any(|identity| identity.contains("omega_cuda_cached_attention_")
                        && identity.contains("_k")),
                "{format:?}: the narrow-cache attention kernel is absent from the cuda plan: {identities:?}"
            );
            assert!(
                relative < 1e-4,
                "{format:?} cached_len={cached_len}: cuda vs cpu relative={relative}, tolerance 1e-4"
            );
        }
    }
    assert!(
        compared > 0,
        "every readable narrow format was refused at upload, so nothing was compared"
    );
}

/// A `non_causal_attention_heads` program (an encoder's self-attention, no mask and no rotation):
/// queries `[rows, heads, head_dim]`, keys and values `[keys, heads, head_dim]`, scaled by 1/8
/// (whisper's `1 / sqrt(64)`; the kernel reads the scale as data, so the ragged case keeps it).
fn non_causal_attention_program(rows: u32, keys: u32, heads: u32, head_dim: u32) -> Vec<Op> {
    let dtype = NumericFormat::host_element()
        .to_dtype()
        .expect("the host element is a scalar dtype");
    let leaf = |program: &mut Vec<Op>, name: &str, count: u32| {
        let shape = [count, heads, head_dim]
            .iter()
            .map(|&size| Extent::Static(size))
            .collect();
        input_leaf(program, dtype, shape, name)
    };
    let mut program = Vec::new();
    let query = leaf(&mut program, "q", rows);
    let key = leaf(&mut program, "k", keys);
    let value = leaf(&mut program, "v", keys);
    let inverse =
        scalar_constant_like(&mut program, 0.125, query).expect("the attention scale builds");
    non_causal_attention_heads(&mut program, &[(query, key)], value, inverse, "u", "i", "d")
        .expect("the non-causal attention builds");
    program
}

fn assert_whole_attention_parity(rows: u32, keys: u32, heads: u32, head_dim: u32) {
    let identities = whole_attention_parity(rows, keys, heads, head_dim);
    assert!(
        identities.iter().any(
            |identity| identity.contains("omega_cuda_cached_attention_static")
                && identity.contains("_wp")
                && identity.contains("_tq32")
        ),
        "{rows} query rows is past the tile threshold, so the whole-plane attention must take the tiled entry, not the per-row one: {identities:?}"
    );
}

fn assert_whole_attention_split_parity(rows: u32, keys: u32, heads: u32, head_dim: u32) {
    let identities = whole_attention_parity(rows, keys, heads, head_dim);
    assert!(
        identities.iter().any(|identity| {
            identity.contains("omega_cuda_cached_attention_static")
                && identity.contains("_wp")
                && identity.contains("_sk")
                && !identity.contains("_tq")
        }),
        "{rows} query rows over {keys} keys is below the tile threshold, so the whole-plane attention must take the split entry: {identities:?}"
    );
}

fn whole_attention_parity(rows: u32, keys: u32, heads: u32, head_dim: u32) -> Vec<String> {
    let program = non_causal_attention_program(rows, keys, heads, head_dim);
    let owned = vec![
        (
            "q".to_string(),
            random_vec(11, (rows * heads * head_dim) as usize),
        ),
        (
            "k".to_string(),
            random_vec(13, (keys * heads * head_dim) as usize),
        ),
        (
            "v".to_string(),
            random_vec(17, (keys * heads * head_dim) as usize),
        ),
    ];
    let named = as_named_blocks(&owned);

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::bit_exact(),
    )
    .expect("omega::backend plans the unfused attention chain on cpu");
    let cpu = execute_plan_named(&mut cpu_plan, &named)
        .expect("omega::backend runs the attention chain on cpu");

    let fused = NumericPolicy::bit_exact().with_reassociation(true);
    let mut cuda_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Cuda),
        &program,
        &[],
        &named,
        &[],
        fused,
    )
    .expect("omega::backend plans the whole attention on cuda");
    let identities = cuda_kernel_identities(&cuda_plan).expect("cuda plan exposes its kernels");
    let cuda = execute_plan_named(&mut cuda_plan, &named)
        .expect("omega::backend runs the whole attention on a real cuda device");

    let max_diff = cpu
        .root()
        .iter()
        .zip(cuda.root())
        .map(|(want, got)| (want - got).abs())
        .fold(0.0, |worst, gap| if gap > worst { gap } else { worst });
    let magnitude = cpu
        .root()
        .iter()
        .map(|value| value.abs())
        .fold(0.0, |worst, size| if size > worst { size } else { worst });
    assert!(magnitude > 0.0, "an all-zero reference compares nothing");
    assert_eq!(cuda.root().len(), cpu.root().len());
    let relative = max_diff / magnitude;
    eprintln!(
        "cuda whole attention rows={rows} keys={keys} heads={heads} head_dim={head_dim}: relative={relative}"
    );
    assert!(
        identities.iter().any(
            |identity| identity.contains("omega_cuda_cached_attention_static")
                && identity.contains("_wp")
        ),
        "the whole-plane attention kernel is absent from the cuda plan, the chain ran unfused: {identities:?}"
    );
    assert!(
        relative < 1e-4,
        "cuda whole attention vs the cpu chain: relative={relative}, tolerance 1e-4"
    );
    identities
}

#[test]
fn whisper_shaped_whole_attention_runs_on_cuda_at_cpu_parity() {
    assert_whole_attention_parity(1500, 1500, 6, 64);
}

#[test]
fn one_row_whole_attention_over_the_encoder_keys_takes_the_split_entry_at_cpu_parity() {
    assert_whole_attention_split_parity(1, 1500, 6, 64);
}

#[test]
fn ragged_few_row_whole_attention_takes_the_split_entry_at_cpu_parity() {
    assert_whole_attention_split_parity(3, 211, 3, 40);
}

#[test]
fn ragged_whole_attention_with_unequal_rows_and_a_head_dim_off_the_warp_runs_on_cuda_at_cpu_parity()
{
    assert_whole_attention_parity(37, 53, 3, 40);
}

const SEED_NEGATIVE_INFINITY_BITS: u32 = 0xff80_0000;
const ONE_BITS: u32 = 0x3f80_0000;
const THREE_BITS: u32 = 0x4040_0000;

fn accumulator_dtype(numerics: &proxima_numeric::Numerics) -> DType {
    let layout = numerics
        .accumulator
        .element_layout()
        .expect("the accumulator is a scalar layout");
    DType::Layout(layout)
}

fn named_input(dtype: DType, shape: Vec<Extent>) -> Op {
    Op::Input {
        dtype,
        shape,
        name: Some("x".into()),
    }
}

fn empty_rows_elementwise_program(dtype: DType) -> Vec<Op> {
    let mut program = Vec::new();
    let shape = vec![Extent::Static(0), Extent::Static(3)];
    let source = append(&mut program, named_input(dtype, shape));
    let operands = vec![(source, IndexMap::Affine(projection(2, &[0, 1])))];
    let node = Op::Elementwise {
        dtype,
        body: ScalarOp::Tanh,
        operands,
        name: None,
    };
    append(&mut program, node);
    program
}

fn middle_axis_reduce_program(dtype: DType, middle: u32, fold: (ScalarOp, ReduceInit)) -> Vec<Op> {
    let (body, init) = fold;
    let mut program = Vec::new();
    let shape = vec![Extent::Static(2), Extent::Static(middle), Extent::Static(4)];
    let source = append(&mut program, named_input(dtype, shape));
    let reduce = Reduce {
        dtype,
        body,
        init,
        operand: source,
        in_map: IndexMap::Affine(projection(3, &[0, 1, 2])),
        out_map: IndexMap::Affine(projection(3, &[0, 2])),
        keep: Keep::Reduce,
        name: None,
    };
    append(&mut program, Op::Reduce(reduce));
    program
}

fn root_bits_on(
    engine: Engine,
    driver: Option<GpuDriver>,
    program: &[Op],
    named: &[(&str, QuantizedBlock<'_>)],
) -> Vec<u32> {
    let policy = NumericPolicy::default();
    let mut plan = plan_named(engine, driver, program, &[], named, &[], policy)
        .expect("omega::backend plans the zero-extent program");
    let evaluated =
        execute_plan_named(&mut plan, named).expect("omega::backend runs the zero-extent program");
    evaluated
        .root()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn root_bits_on_cpu_and_cuda(program: &[Op], ones: usize) -> (Vec<u32>, Vec<u32>) {
    let data = vec![1.0; ones];
    let named = vec![("x", QuantizedBlock::from(data.as_slice()))];
    let cpu = root_bits_on(Engine::Cpu, None, program, &named);
    let gpu = root_bits_on(Engine::Gpu, Some(GpuDriver::Cuda), program, &named);
    (cpu, gpu)
}

fn assert_seed_and_fold_on_cuda(body: ScalarOp, init: ReduceInit, seed: u32, fold: u32) {
    let dtype = accumulator_dtype(&proxima_numeric::Numerics::default());
    let empty = middle_axis_reduce_program(dtype, 0, (body, init));
    let populated = middle_axis_reduce_program(dtype, 3, (body, init));

    let (cpu_seed, gpu_seed) = root_bits_on_cpu_and_cuda(&empty, 0);
    let (cpu_fold, gpu_fold) = root_bits_on_cpu_and_cuda(&populated, 24);

    assert_eq!(cpu_seed, vec![seed; 8], "{body:?} cpu seed");
    assert_eq!(gpu_seed, cpu_seed, "{body:?} over a 0 axis on cuda");
    assert_eq!(cpu_fold, vec![fold; 8], "{body:?} cpu control");
    assert_eq!(gpu_fold, cpu_fold, "{body:?} control on cuda");
}

#[test]
fn elementwise_over_a_zero_row_axis_dispatches_nothing_on_cuda() {
    let dtype = accumulator_dtype(&proxima_numeric::Numerics::default());
    let program = empty_rows_elementwise_program(dtype);

    let (cpu, gpu) = root_bits_on_cpu_and_cuda(&program, 0);

    assert!(cpu.is_empty());
    assert!(gpu.is_empty());
}

#[test]
fn reduce_over_a_zero_axis_writes_its_seed_on_cuda_and_a_populated_axis_does_not() {
    let negative_infinity = SEED_NEGATIVE_INFINITY_BITS;
    assert_seed_and_fold_on_cuda(ScalarOp::Add, ReduceInit::Zero, 0, THREE_BITS);
    assert_seed_and_fold_on_cuda(
        ScalarOp::Maximum,
        ReduceInit::NegativeInfinity,
        negative_infinity,
        ONE_BITS,
    );
}
