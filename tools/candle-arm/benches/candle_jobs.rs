//! candle against omega and proxima on the three jobs of
//! `docs/proxima-vs-x/omega-vs-candle.md`: tensor math, gradient, load saved
//! weights. Both arms of a group do the same work on the same inputs and a
//! parity check runs before any timing, so a pair of rows is comparable.
//!
//! the element type is never spelled here: it is inferred from the one block
//! constructor omega binds data through, and the program dtype is read from a
//! weights file the way a bound tensor carries its format.
//!
//! run: `cargo bench --manifest-path tools/candle-arm/Cargo.toml --bench candle_jobs`
//! (add `-- --test` to run every id once without timing)

use std::collections::HashMap;
use std::hint::black_box;
use std::path::{Path, PathBuf};

use bytemuck::Pod;
use candle_core::{Device, Tensor, Var, WithDType};
use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, BenchmarkId, Criterion, criterion_group, criterion_main};
use num_traits::{Float, NumCast, ToPrimitive};
use omega::backend::{execute_plan_named, plan_named_with_config};
use omega::config::RuntimeConfig;
use proxima_autograd::adjoint::differentiate;
use proxima_numeric::DType;
use proxima_safetensors::{HEADER_LEN_BYTES, parse_complete};
use proxima_tensor::cpu::Evaluated;
use proxima_tensor::map::{self, IndexMap};
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{
    Extent, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp, append, infer,
};

const CONTRACTION_SHAPES: [(&str, usize, usize, usize); 3] = [
    ("2x3_by_3x4", 2, 3, 4),
    ("64x64", 64, 64, 64),
    ("256x256", 256, 256, 256),
];
const GRADIENT_LENGTHS: [(&str, usize); 2] = [("3", 3), ("4096", 4096)];
const WEIGHT_LENGTHS: [(&str, usize); 2] = [("24_elems", 24), ("4Mi_elems", 4 << 20)];
const ARANGE_LIMIT: usize = 12;

fn cpu_config() -> RuntimeConfig {
    RuntimeConfig {
        engine: "cpu".into(),
        ..RuntimeConfig::default()
    }
}

fn centered(index: usize) -> i32 {
    ((index * 31 + 7) % 97) as i32 - 48
}

fn number<T: NumCast>(source: impl ToPrimitive) -> T {
    NumCast::from(source).expect("the value fits the element type")
}

fn values<T: WithDType + Float>(len: usize) -> Vec<T> {
    if len <= ARANGE_LIMIT {
        return (0..len).map(number).collect();
    }
    (0..len).map(|index| number(centered(index))).collect()
}

// binding through `From` is what fixes the element type: omega has one impl
fn block<'a, T>(data: &'a [T]) -> QuantizedBlock<'a>
where
    QuantizedBlock<'a>: From<&'a [T]>,
{
    QuantizedBlock::from(data)
}

fn assert_close<T: WithDType + Float>(label: &str, actual: &[T], expected: &[T]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    let tolerance: T = number(1e-4);
    let mut worst = T::zero();
    for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
        let diff = (*got - *want).abs() / Float::max(want.abs(), T::one());
        assert!(diff <= tolerance, "{label}[{index}]: {got} vs {want}");
        worst = Float::max(diff, worst);
    }
    eprintln!("parity {label}: max relative diff {worst}");
}

fn identity(rank: u16) -> IndexMap {
    IndexMap::Affine(map::projection(rank, &(0..rank).collect::<Vec<u16>>()))
}

fn broadcast(rank: u16) -> IndexMap {
    IndexMap::Affine(map::projection(rank, &[]))
}

struct Program {
    dtype: DType,
    ops: Vec<Op>,
}

impl Program {
    fn new(dtype: DType) -> Self {
        Self {
            dtype,
            ops: Vec::new(),
        }
    }

    fn input(&mut self, name: &str, shape: &[usize]) -> NodeId {
        let shape = shape
            .iter()
            .map(|dim| Extent::Static(*dim as u32))
            .collect();
        let op = Op::Input {
            dtype: self.dtype,
            shape,
            name: Some(name.into()),
        };
        append(&mut self.ops, op)
    }

    fn elementwise(&mut self, body: ScalarOp, operands: Vec<(NodeId, IndexMap)>) -> NodeId {
        let op = Op::Elementwise {
            dtype: self.dtype,
            body,
            operands,
            name: None,
        };
        append(&mut self.ops, op)
    }

    fn constant(&mut self, value: ConstantLiteral) -> NodeId {
        let op = Op::Constant {
            dtype: self.dtype,
            shape: Vec::new(),
            value,
        };
        append(&mut self.ops, op)
    }

    fn reduce_add(&mut self, operand: NodeId, in_map: IndexMap, out_map: IndexMap) -> NodeId {
        let op = Op::Reduce(Reduce {
            dtype: self.dtype,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand,
            in_map,
            out_map,
            keep: Keep::Reduce,
            name: None,
        });
        append(&mut self.ops, op)
    }
}

fn write_weights<T: WithDType>(dir: &Path, label: &str, data: Vec<T>) -> PathBuf {
    let path = dir.join(format!("{label}.safetensors"));
    let len = data.len();
    let tensor = Tensor::from_vec(data, len, &Device::Cpu).expect("weights tensor");
    let tensors = HashMap::from([("t".to_string(), tensor)]);
    candle_core::safetensors::save(&tensors, &path).expect("candle writes the weights file");
    path
}

// the program dtype is read off a bound tensor: a weights file candle wrote
fn float_dtype(dir: &Path) -> DType {
    let data = values(1);
    let _witness = block(&data);
    let path = write_weights(dir, "probe", data);
    let bytes = std::fs::read(path).expect("probe file reads");
    parse_complete(&bytes).expect("probe file parses").tensors[0].dtype
}

// the contraction spelling `proxima-tensor/src/shape.rs:1015` and `cpu/step_plan.rs:519` use:
// multiply over the (row, column, inner) space, then add-reduce the inner axis
fn contraction_program(
    dtype: DType,
    rows: usize,
    inner: usize,
    columns: usize,
) -> (Vec<Op>, NodeId) {
    let mut program = Program::new(dtype);
    let lhs = program.input("lhs", &[rows, inner]);
    let rhs = program.input("rhs", &[inner, columns]);
    let lhs_map = IndexMap::Affine(map::projection(3, &[0, 2]));
    let rhs_map = IndexMap::Affine(map::projection(3, &[2, 1]));
    let product = program.elementwise(ScalarOp::Multiply, vec![(lhs, lhs_map), (rhs, rhs_map)]);
    let sum_in = IndexMap::Affine(map::projection(3, &[0, 1, 2]));
    let sum_out = IndexMap::Affine(map::projection(3, &[0, 1]));
    let sum = program.reduce_add(product, sum_in, sum_out);
    (program.ops, sum)
}

fn bench_contraction_shape(
    group: &mut BenchmarkGroup<'_, WallTime>,
    dtype: DType,
    label: &str,
    shape: (usize, usize, usize),
) {
    let (rows, inner, columns) = shape;
    let (lhs, rhs) = (values(rows * inner), values(inner * columns));
    let (program, output) = contraction_program(dtype, rows, inner, columns);
    let named = [("lhs", block(&lhs)), ("rhs", block(&rhs))];
    let (mut plan, _) = plan_named_with_config(&cpu_config(), &program, &[], &named, &[output])
        .expect("contraction plans on the cpu engine");
    let candle_lhs = Tensor::from_slice(&lhs, (rows, inner), &Device::Cpu).expect("candle lhs");
    let candle_rhs = Tensor::from_slice(&rhs, (inner, columns), &Device::Cpu).expect("candle rhs");
    let candle_out = candle_lhs.matmul(&candle_rhs).expect("candle product");
    let want = candle_out
        .flatten_all()
        .and_then(|flat| flat.to_vec1())
        .expect("candle values");
    let got = execute_plan_named(&mut plan, &named).expect("omega contraction executes");
    assert_eq!(
        got.shape(),
        [rows as u64, columns as u64],
        "omega output shape"
    );
    assert_close(label, got.root(), &want);
    group.bench_function(BenchmarkId::new("proxima", label), |bencher| {
        bencher.iter(|| {
            black_box(execute_plan_named(&mut plan, &named).expect("omega contraction executes"))
        });
    });
    group.bench_function(BenchmarkId::new("candle", label), |bencher| {
        bencher.iter(|| black_box(candle_lhs.matmul(&candle_rhs).expect("candle product")));
    });
}

fn bench_tensor_math(criterion: &mut Criterion) {
    let dir = tempfile::tempdir().expect("tempdir");
    let dtype = float_dtype(dir.path());
    let mut group = criterion.benchmark_group("candle_jobs/tensor_math");
    for (label, rows, inner, columns) in CONTRACTION_SHAPES {
        bench_contraction_shape(&mut group, dtype, label, (rows, inner, columns));
    }
    group.finish();
}

// y = x*x + 5x + 4 summed to a scalar loss: the gradient of the sum is 2x + 5 per element, the
// same values candle's `backward` seeds with ones for `simple_grad`
fn gradient_program(dtype: DType, len: usize) -> (Vec<Op>, NodeId) {
    let mut program = Program::new(dtype);
    let x = program.input("x", &[len]);
    let square = program.elementwise(ScalarOp::Multiply, vec![(x, identity(1)), (x, identity(1))]);
    let five = program.constant(5.0);
    let scaled = program.elementwise(
        ScalarOp::Multiply,
        vec![(x, identity(1)), (five, broadcast(1))],
    );
    let partial = program.elementwise(
        ScalarOp::Add,
        vec![(square, identity(1)), (scaled, identity(1))],
    );
    let four = program.constant(4.0);
    let curve = program.elementwise(
        ScalarOp::Add,
        vec![(partial, identity(1)), (four, broadcast(1))],
    );
    let loss = program.reduce_add(curve, identity(1), broadcast(1));
    (program.ops, loss)
}

fn gradient_input<T: WithDType + Float>(len: usize) -> Vec<T> {
    if len == 3 {
        return [3, 1, 4].map(number).to_vec();
    }
    values(len)
}

fn expected_gradient<T: WithDType + Float>(x: &[T]) -> Vec<T> {
    let (slope, offset): (T, T) = (number(2), number(5));
    x.iter().map(|value| *value * slope + offset).collect()
}

fn assert_page_gradient<T: WithDType + Float>(want: &[T]) {
    let page: Vec<T> = [11, 7, 13].into_iter().map(number).collect();
    assert!(want == page, "2x + 5 at x = [3, 1, 4]");
}

fn candle_gradient<T: WithDType>(x: &[T]) -> candle_core::Result<Tensor> {
    let var = Var::from_slice(x, x.len(), &Device::Cpu)?;
    let x = var.as_tensor();
    let y = (((x * x)? + x * 5.0)? + 4.0)?;
    let grads = y.backward()?;
    let grad = grads
        .get(x)
        .ok_or_else(|| candle_core::Error::Msg("no grad for x".into()))?;
    Ok(grad.clone())
}

fn proxima_gradient<'a, T>(program: &[Op], loss: NodeId, x: &'a [T]) -> Evaluated
where
    QuantizedBlock<'a>: From<&'a [T]>,
{
    let shapes = infer(program, &[]).expect("the program infers");
    let differentiated = differentiate(program, loss, &shapes).expect("scalar loss differentiates");
    let grad = differentiated
        .gradient_of_named("x")
        .expect("x feeds the loss");
    let named = [("x", block(x))];
    let (mut plan, _) =
        plan_named_with_config(&cpu_config(), &differentiated.program, &[], &named, &[grad])
            .expect("backward program plans");
    execute_plan_named(&mut plan, &named).expect("backward executes")
}

fn bench_gradient_len(
    group: &mut BenchmarkGroup<'_, WallTime>,
    dtype: DType,
    label: &str,
    len: usize,
) {
    let x = gradient_input(len);
    let (program, loss) = gradient_program(dtype, len);
    let want = expected_gradient(&x);
    let candle_grad = candle_gradient(&x)
        .and_then(|grad| grad.to_vec1())
        .expect("candle backward");
    assert_close("candle gradient", &candle_grad, &want);
    let once = proxima_gradient(&program, loss, &x);
    assert_close("proxima gradient", once.root(), &want);
    if len == 3 {
        assert_page_gradient(&want);
    }
    let shapes = infer(&program, &[]).expect("the program infers");
    let differentiated =
        differentiate(&program, loss, &shapes).expect("scalar loss differentiates");
    let grad = differentiated
        .gradient_of_named("x")
        .expect("x feeds the loss");
    let named = [("x", block(&x))];
    let (mut plan, _) =
        plan_named_with_config(&cpu_config(), &differentiated.program, &[], &named, &[grad])
            .expect("backward program plans");
    group.bench_function(BenchmarkId::new("proxima", label), |bencher| {
        bencher
            .iter(|| black_box(execute_plan_named(&mut plan, &named).expect("backward executes")));
    });
    group.bench_function(
        BenchmarkId::new("proxima_with_differentiate", label),
        |bencher| {
            bencher.iter(|| black_box(proxima_gradient(&program, loss, &x)));
        },
    );
    group.bench_function(BenchmarkId::new("candle", label), |bencher| {
        bencher.iter(|| black_box(candle_gradient(&x).expect("candle backward")));
    });
}

fn bench_gradient(criterion: &mut Criterion) {
    let dir = tempfile::tempdir().expect("tempdir");
    let dtype = float_dtype(dir.path());
    let mut group = criterion.benchmark_group("candle_jobs/gradient");
    for (label, len) in GRADIENT_LENGTHS {
        bench_gradient_len(&mut group, dtype, label, len);
    }
    group.finish();
}

struct LoadedTensor<T> {
    name: String,
    shape: Vec<u64>,
    data: Vec<T>,
}

fn load_proxima<T>(path: &Path) -> Vec<LoadedTensor<T>>
where
    T: Pod,
    QuantizedBlock<'static>: From<&'static [T]>,
{
    let bytes = std::fs::read(path).expect("weights file reads");
    let manifest = parse_complete(&bytes).expect("weights file parses");
    let prefix = bytes[..HEADER_LEN_BYTES]
        .try_into()
        .expect("header length prefix");
    let data_start = HEADER_LEN_BYTES + u64::from_le_bytes(prefix) as usize;
    manifest
        .tensors
        .iter()
        .map(|entry| {
            let (begin, end) = entry.data_offsets;
            let raw = &bytes[data_start + begin as usize..data_start + end as usize];
            LoadedTensor {
                name: entry.name.clone(),
                shape: entry.shape.clone(),
                data: bytemuck::pod_collect_to_vec(raw),
            }
        })
        .collect()
}

fn assert_load_parity<T>(path: &Path)
where
    T: Pod + WithDType + Float,
    QuantizedBlock<'static>: From<&'static [T]>,
{
    let candle = candle_core::safetensors::load(path, &Device::Cpu).expect("candle loads");
    let proxima = load_proxima::<T>(path);
    assert_eq!(candle.len(), proxima.len(), "tensor count");
    for loaded in &proxima {
        let theirs = candle
            .get(&loaded.name)
            .expect("candle has the same tensor name");
        let shape: Vec<u64> = theirs.dims().iter().map(|dim| *dim as u64).collect();
        assert_eq!(shape, loaded.shape, "shape of {}", loaded.name);
        let want = theirs
            .flatten_all()
            .and_then(|flat| flat.to_vec1::<T>())
            .expect("candle values");
        assert_close(&loaded.name, &loaded.data, &want);
    }
}

fn bench_weights_file<T>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    dir: &Path,
    label: &str,
    data: Vec<T>,
) where
    T: Pod + WithDType + Float,
    QuantizedBlock<'static>: From<&'static [T]>,
{
    let path = &write_weights(dir, label, data);
    assert_load_parity::<T>(path);
    group.bench_function(BenchmarkId::new("proxima", label), |bencher| {
        bencher.iter(|| black_box(load_proxima::<T>(path)));
    });
    group.bench_function(BenchmarkId::new("candle", label), |bencher| {
        bencher.iter(|| {
            black_box(candle_core::safetensors::load(path, &Device::Cpu).expect("candle loads"))
        });
    });
}

fn bench_load_weights(criterion: &mut Criterion) {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut group = criterion.benchmark_group("candle_jobs/load_weights");
    group.sample_size(30);
    for (label, len) in WEIGHT_LENGTHS {
        bench_weights_file(&mut group, dir.path(), label, values(len));
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_tensor_math,
    bench_gradient,
    bench_load_weights
);
criterion_main!(benches);
