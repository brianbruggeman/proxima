//! PyTorch (libtorch, through the `tch` crate) against omega and proxima on the three jobs of
//! `docs/proxima-vs-x/omega-vs-pytorch.md`: tensor math, train a network, load a saved model.
//! Both arms of a group do the same work on the same inputs and a parity check runs before any
//! timing, so a pair of rows is comparable.
//!
//! the element type is never spelled here: it is inferred from the one block constructor omega
//! binds data through and from proxima's `train_step` signature, and the program dtype is read
//! from a weights file the way a bound tensor carries its format.
//!
//! incumbent: `tch` 0.27.0 over libtorch 2.15.0, CPU build, macOS arm64 (`torch-sys` 0.27.0
//! pins 2.15.0, `torch-sys/build.rs:13`). The `download-libtorch` feature cannot serve this
//! host: it asks the PyPI index for `torch-2.15.0-cp311-none-macosx_11_0_arm64.whl`, a filename
//! that release does not carry (it carries `cp311-cp311-macosx_14_0_arm64`), so the build panics.
//! The libtorch archive is fetched instead from
//! `https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.15.0.zip`, 114005686 bytes,
//! sha256 `9fb883c4defb251733a068c6776bc9937e5a20543ed9d5d9c88a395c287a6b70`; unpacked,
//! `libtorch/build-version` reads 2.15.0 and `libtorch/lib/libtorch_cpu.dylib` has sha256
//! `a4ef88210d1fc82ffcd24f4c33d2bbdb78fd4082ebcaedbd22b7d925cf19ba01`. Unpack it into
//! `<assets>/libtorch-2.15.0/` and build and run with `LIBTORCH=<assets>/libtorch-2.15.0/libtorch`
//! and `DYLD_LIBRARY_PATH=$LIBTORCH/lib`.
//!
//! threads: `tch::set_num_threads(1)` pins libtorch's intra-op pool to one thread for every
//! timed arm. The proxima arms spawn no pool in this build (`proxima-tensor`'s CPU evaluator and
//! omega's CPU engine are single-threaded).
//!
//! what each job times (one criterion iteration):
//! - `tensor_math`: omega `execute_plan_named` on a plan built once outside the timer (multiply
//!   over the (row, column, inner) space then add-reduce the inner axis), against
//!   `lhs.matmul(&rhs)` on prebuilt tensors.
//! - `train_step`: one `proxima_autograd::train::train_step` (forward, backward, Adam update of
//!   every parameter, state re-bound) against one `Optimizer::backward_step` over the same
//!   forward. Batches are prebuilt and cycled; data preparation is outside the timer.
//! - `load_weights`: a safetensors file on disk to tensors in memory: `parse_complete` plus a
//!   copy of each payload on the proxima side, `Tensor::read_safetensors` on the tch side.
//!
//! data: real MNIST idx files under `PROXIMA_MNIST_DIR` (`train/train-images-idx3-ubyte`,
//! `train/train-labels-idx1-ubyte`), the same files `proxima-autograd/benches/train_step_lane.rs`
//! reads.
//!
//! run: `PROXIMA_MNIST_DIR=<dir> cargo bench --manifest-path tools/torch-arm/Cargo.toml --bench torch_jobs`
//! (add `-- --test` to run every id once without timing)

use std::fmt::Display;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Once;
use std::time::{Duration, Instant};

use bytemuck::Pod;
use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, BenchmarkId, Criterion, criterion_group, criterion_main};
use num_traits::{Float, NumCast, ToPrimitive};
use omega::backend::{execute_plan_named, plan_named_with_config};
use omega::config::RuntimeConfig;
use omega::cpu_step::cpu_step_binder;
use proxima_autograd::activation::relu;
use proxima_autograd::adjoint::differentiate_wanted;
use proxima_autograd::loss::softmax_cross_entropy;
use proxima_autograd::optimizer::{AdamConfig, AdamOperands, adam_step, step_input};
use proxima_autograd::train::train_step;
use proxima_numeric::DType;
use proxima_safetensors::{HEADER_LEN_BYTES, parse_complete};
use proxima_safetensors::{SafetensorsModel, TensorPayload, write_complete};
use proxima_tensor::map::{self, IndexMap};
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{
    Extent, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp, append, infer,
};
use tch::kind::Element;
use tch::nn::{self, OptimizerConfig};
use tch::{Device, Tensor};

const CONTRACTION_SHAPES: [(&str, usize, usize, usize); 3] = [
    ("2x3_by_3x4", 2, 3, 4),
    ("64x64", 64, 64, 64),
    ("256x256", 256, 256, 256),
];
const WEIGHT_LENGTHS: [(&str, usize); 2] = [("24_elems", 24), ("4Mi_elems", 4 << 20)];
const ARANGE_LIMIT: usize = 12;
const ADD_LEN: usize = 4;
const ADD_LABEL: &str = "add_4";
static INTEROP_ONCE: Once = Once::new();

// the workload of `proxima-autograd/benches/train_step_lane.rs`
const IN_DIM: usize = 28 * 28;
const HIDDEN_DIM: usize = 128;
const OUT_DIM: usize = 10;
const BATCH: usize = 32;
const TRAIN_EXAMPLES: usize = 4096;
const PARITY_STEPS: usize = 20;
const TRAINING_LABEL: &str = "mlp_784-128-10_batch_32";
const PARAMETERS: [(&str, &[usize]); 4] = [
    ("w1", &[IN_DIM, HIDDEN_DIM]),
    ("b1", &[HIDDEN_DIM]),
    ("w2", &[HIDDEN_DIM, OUT_DIM]),
    ("b2", &[OUT_DIM]),
];

// a relative tolerance is one over these
const KERNEL_TOLERANCE_INVERSE: u32 = 10_000;
const TRAINING_TOLERANCE_INVERSE: u32 = 1_000;

fn cpu_config() -> RuntimeConfig {
    RuntimeConfig {
        engine: "cpu".into(),
        ..RuntimeConfig::default()
    }
}

fn one_thread() {
    tch::set_num_threads(1);
    // libtorch rejects a second interop-pool resize once work has run
    INTEROP_ONCE.call_once(|| tch::set_num_interop_threads(1));
}

fn centered(index: usize) -> i32 {
    ((index * 31 + 7) % 97) as i32 - 48
}

fn number<T: NumCast>(source: impl ToPrimitive) -> T {
    NumCast::from(source).expect("the value fits the element type")
}

// the learning rate of `train_step_lane.rs`, in whatever width the consumer takes
fn learning_rate<T: NumCast>() -> T {
    number(0.001)
}

fn values<T: Float>(len: usize) -> Vec<T> {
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

fn assert_close<T: Float + Display>(
    label: &str,
    actual: &[T],
    expected: &[T],
    tolerance_inverse: u32,
) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    let tolerance = T::one() / number(tolerance_inverse);
    let mut worst = T::zero();
    for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
        let diff = (*got - *want).abs() / Float::max(want.abs(), T::one());
        assert!(
            diff <= tolerance,
            "{label}[{index}]: {got} vs {want} (relative {diff})"
        );
        worst = Float::max(diff, worst);
    }
    eprintln!("parity {label}: max relative diff {worst}");
}

fn shape_i64(shape: &[usize]) -> Vec<i64> {
    shape.iter().map(|dim| *dim as i64).collect()
}

fn tensor_values<T: Element + Copy>(tensor: &Tensor) -> Vec<T> {
    Vec::<T>::try_from(&tensor.flatten(0, -1)).expect("tensor values")
}

fn identity(rank: u16) -> IndexMap {
    IndexMap::Affine(map::projection(rank, &(0..rank).collect::<Vec<u16>>()))
}

fn axes(rank: u16, selected: &[u16]) -> IndexMap {
    IndexMap::Affine(map::projection(rank, selected))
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

type NamedTensors<'a, T> = Vec<(&'a str, Vec<i64>, &'a [T])>;

// the incumbent's own writer produces every weights file the load arms read
fn write_weights<T: Element>(dir: &Path, label: &str, tensors: &NamedTensors<'_, T>) -> PathBuf {
    let path = dir.join(format!("{label}.safetensors"));
    let named: Vec<(&str, Tensor)> = tensors
        .iter()
        .map(|(name, shape, data)| (*name, Tensor::from_slice(data).reshape(shape)))
        .collect();
    Tensor::write_safetensors(&named, &path).expect("tch writes the weights file");
    path
}

// the program dtype is read off a bound tensor: a weights file tch wrote
fn float_dtype(dir: &Path) -> DType {
    let data = values(1);
    let _witness = block(&data);
    let path = write_weights(dir, "probe", &vec![("t", vec![1], data.as_slice())]);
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
    let torch_lhs = Tensor::from_slice(&lhs).reshape([rows as i64, inner as i64]);
    let torch_rhs = Tensor::from_slice(&rhs).reshape([inner as i64, columns as i64]);
    let want = tensor_values(&torch_lhs.matmul(&torch_rhs));
    let got = execute_plan_named(&mut plan, &named).expect("omega contraction executes");
    assert_eq!(
        got.shape(),
        [rows as u64, columns as u64],
        "omega output shape"
    );
    assert_close(label, got.root(), &want, KERNEL_TOLERANCE_INVERSE);
    group.bench_function(BenchmarkId::new("proxima", label), |bencher| {
        bencher.iter(|| {
            black_box(execute_plan_named(&mut plan, &named).expect("omega contraction executes"))
        });
    });
    group.bench_function(BenchmarkId::new("torch", label), |bencher| {
        bencher.iter(|| black_box(torch_lhs.matmul(&torch_rhs)));
    });
}

// the elementwise add of `omega/examples/omega_hello_tensor.rs`, four elements per operand
fn bench_add(group: &mut BenchmarkGroup<'_, WallTime>, dtype: DType) {
    let left = values(ADD_LEN);
    let right: Vec<_> = left.iter().rev().copied().collect();
    let mut program = Program::new(dtype);
    let lhs = program.input("a", &[ADD_LEN]);
    let rhs = program.input("b", &[ADD_LEN]);
    let sum = program.elementwise(ScalarOp::Add, vec![(lhs, identity(1)), (rhs, identity(1))]);
    let named = [("a", block(&left)), ("b", block(&right))];
    let (mut plan, _) = plan_named_with_config(&cpu_config(), &program.ops, &[], &named, &[sum])
        .expect("add plans on the cpu engine");
    let torch_left = Tensor::from_slice(&left);
    let torch_right = Tensor::from_slice(&right);
    let want = tensor_values(&(&torch_left + &torch_right));
    let got = execute_plan_named(&mut plan, &named).expect("omega add executes");
    assert_eq!(got.shape(), [ADD_LEN as u64], "omega output shape");
    assert_close(ADD_LABEL, got.root(), &want, KERNEL_TOLERANCE_INVERSE);
    group.bench_function(BenchmarkId::new("proxima", ADD_LABEL), |bencher| {
        bencher
            .iter(|| black_box(execute_plan_named(&mut plan, &named).expect("omega add executes")));
    });
    group.bench_function(BenchmarkId::new("torch", ADD_LABEL), |bencher| {
        bencher.iter(|| black_box(&torch_left + &torch_right));
    });
}

fn bench_tensor_math(criterion: &mut Criterion) {
    one_thread();
    let dir = tempfile::tempdir().expect("tempdir");
    let dtype = float_dtype(dir.path());
    let mut group = criterion.benchmark_group("torch_jobs/tensor_math");
    bench_add(&mut group, dtype);
    for (label, rows, inner, columns) in CONTRACTION_SHAPES {
        bench_contraction_shape(&mut group, dtype, label, (rows, inner, columns));
    }
    group.finish();
}

fn he_init<T: Float>(seed: u64, count: usize, fan_in: usize) -> Vec<T> {
    let scale = (number::<T>(2) / number::<T>(fan_in)).sqrt();
    let unit: T = number(1u64 << 24);
    let mut state = seed;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let uniform = number::<T>(state >> 40) / unit * number(2) - T::one();
            uniform * scale
        })
        .collect()
}

// verbatim of `train_step_lane.rs`'s idx3/idx1 header parse
fn idx_header(bytes: &[u8]) -> (usize, Vec<usize>) {
    let dimension_count = bytes[3] as usize;
    let item_count = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let extents = (1..dimension_count)
        .map(|axis| {
            let offset = 4 + axis * 4;
            let word = [
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ];
            u32::from_be_bytes(word) as usize
        })
        .collect();
    (item_count, extents)
}

fn mnist_path(file: &str) -> PathBuf {
    let dir = std::env::var("PROXIMA_MNIST_DIR")
        .expect("PROXIMA_MNIST_DIR names the directory holding train/ and test/ idx files");
    Path::new(&dir).join("train").join(file)
}

fn load_normalized_images<T: Float>(limit: usize) -> Vec<T> {
    let bytes = std::fs::read(mnist_path("train-images-idx3-ubyte")).expect("read idx3 images");
    let (item_count, extents) = idx_header(&bytes);
    let pixel_count = extents.iter().product::<usize>();
    let take = item_count.min(limit);
    let header_length = 4 + extents.len() * 4 + 4;
    let mean: T = number(0.1307);
    let deviation: T = number(0.3081);
    bytes[header_length..header_length + take * pixel_count]
        .iter()
        .map(|&pixel| (number::<T>(pixel) / number(255) - mean) / deviation)
        .collect()
}

fn load_labels(limit: usize) -> Vec<u8> {
    let bytes = std::fs::read(mnist_path("train-labels-idx1-ubyte")).expect("read idx1 labels");
    let (item_count, _extents) = idx_header(&bytes);
    bytes[8..8 + item_count.min(limit)].to_vec()
}

fn one_hot<T: Float>(labels: &[u8]) -> Vec<T> {
    let mut rows = vec![T::zero(); labels.len() * OUT_DIM];
    for (index, &label) in labels.iter().enumerate() {
        rows[index * OUT_DIM + label as usize] = T::one();
    }
    rows
}

fn batched_dense(program: &mut Program, x: NodeId, w: NodeId, b: NodeId) -> NodeId {
    let product = program.elementwise(
        ScalarOp::Multiply,
        vec![(w, axes(3, &[1, 2])), (x, axes(3, &[0, 1]))],
    );
    let product_sum = program.reduce_add(product, identity(3), axes(3, &[0, 2]));
    program.elementwise(
        ScalarOp::Add,
        vec![(product_sum, identity(2)), (b, axes(2, &[1]))],
    )
}

struct Network {
    program: Program,
    parameters: [NodeId; 4],
    loss: NodeId,
}

// `train_step_lane.rs`'s `build_network`: x @ w1 + b1, relu, @ w2 + b2, softmax cross-entropy
// summed over the batch then scaled by 1/batch
fn build_network(dtype: DType) -> Network {
    let mut program = Program::new(dtype);
    let x = program.input("x", &[BATCH, IN_DIM]);
    let y = program.input("y", &[BATCH, OUT_DIM]);
    let parameters = PARAMETERS.map(|(name, shape)| program.input(name, shape));
    let [w1, b1, w2, b2] = parameters;
    let hidden_pre = batched_dense(&mut program, x, w1, b1);
    let hidden = relu(&mut program.ops, dtype, hidden_pre, 2);
    let logits = batched_dense(&mut program, hidden, w2, b2);
    let summed = softmax_cross_entropy(&mut program.ops, dtype, logits, y, 2, 1);
    let batch_scale = number::<ConstantLiteral>(1) / number::<ConstantLiteral>(BATCH);
    let inverse_batch = program.constant(batch_scale);
    let loss = program.elementwise(
        ScalarOp::Multiply,
        vec![(summed, identity(0)), (inverse_batch, identity(0))],
    );
    Network {
        program,
        parameters,
        loss,
    }
}

struct TrainingProgram {
    ops: Vec<Op>,
    loss: NodeId,
    rebind: Vec<(NodeId, &'static str)>,
}

// the four parameter names, and the moment-buffer names that travel with each, in the lane's order
const STATE_NAMES: [[&str; 3]; 4] = [
    ["w1", "m_w1", "v_w1"],
    ["b1", "m_b1", "v_b1"],
    ["w2", "m_w2", "v_w2"],
    ["b2", "m_b2", "v_b2"],
];

// differentiate over the four parameters, then one Adam update per parameter; the moment
// buffers and the step counter are inputs re-bound by name each step, exactly as the lane does
fn build_training_program(dtype: DType) -> TrainingProgram {
    let network = build_network(dtype);
    let shapes = infer(&network.program.ops, &[]).expect("the network infers");
    let differentiated = differentiate_wanted(
        &network.program.ops,
        network.loss,
        &network.parameters,
        &shapes,
    )
    .expect("scalar loss differentiates");
    let mut program = Program::new(dtype);
    program.ops = differentiated.program.clone();
    let config = AdamConfig {
        learning_rate: learning_rate(),
        ..AdamConfig::default()
    };
    let step_node = step_input(&mut program.ops, "step");
    let mut rebind = Vec::new();
    let rows = PARAMETERS.iter().zip(STATE_NAMES).zip(network.parameters);
    for (((name, shape), [param_name, first_name, second_name]), param) in rows {
        let grad = differentiated
            .gradient_of_named(name)
            .expect("the parameter feeds the loss");
        let first = program.input(first_name, shape);
        let second = program.input(second_name, shape);
        let operands = AdamOperands {
            param,
            grad,
            m: first,
            v: second,
        };
        let rank = shape.len() as u16;
        let (new_param, new_first, new_second) =
            adam_step(&mut program.ops, &config, rank, operands, step_node)
                .expect("step layouts are supported");
        rebind.extend([
            (new_param, param_name),
            (new_first, first_name),
            (new_second, second_name),
        ]);
    }
    TrainingProgram {
        ops: program.ops,
        loss: network.loss,
        rebind,
    }
}

fn initial_parameters<T: Float>() -> Vec<Vec<T>> {
    vec![
        he_init(0x9E37_79B9, IN_DIM * HIDDEN_DIM, IN_DIM),
        vec![T::zero(); HIDDEN_DIM],
        he_init(0x8542_D2C3, HIDDEN_DIM * OUT_DIM, HIDDEN_DIM),
        vec![T::zero(); OUT_DIM],
    ]
}

// each parameter followed by its zeroed first and second moments, in the lane's own order
fn initial_state<T: Float>(parameters: Vec<Vec<T>>) -> Vec<(String, Vec<T>)> {
    let mut state = Vec::new();
    for (names, data) in STATE_NAMES.iter().zip(parameters) {
        let zeros = vec![T::zero(); data.len()];
        let [param_name, first_name, second_name] = names;
        state.push(((*param_name).into(), data));
        state.push(((*first_name).into(), zeros.clone()));
        state.push(((*second_name).into(), zeros));
    }
    state
}

struct Batches<T> {
    images: Vec<Vec<T>>,
    one_hot: Vec<Vec<T>>,
    labels: Vec<Vec<i64>>,
}

fn load_batches<T: Float>() -> Batches<T> {
    let images: Vec<T> = load_normalized_images(TRAIN_EXAMPLES);
    let labels = load_labels(TRAIN_EXAMPLES);
    let count = TRAIN_EXAMPLES / BATCH;
    Batches {
        images: (0..count)
            .map(|index| images[index * BATCH * IN_DIM..(index + 1) * BATCH * IN_DIM].to_vec())
            .collect(),
        one_hot: (0..count)
            .map(|index| one_hot(&labels[index * BATCH..(index + 1) * BATCH]))
            .collect(),
        labels: (0..count)
            .map(|index| {
                labels[index * BATCH..(index + 1) * BATCH]
                    .iter()
                    .map(|label| number::<i64>(*label))
                    .collect()
            })
            .collect(),
    }
}

fn named_for_step<'a, T>(
    image: &'a [T],
    target: &'a [T],
    step: &'a [T],
    state: &'a [(String, Vec<T>)],
) -> Vec<(&'a str, &'a [T])> {
    [("x", image), ("y", target), ("step", step)]
        .into_iter()
        .chain(
            state
                .iter()
                .map(|(name, data)| (name.as_str(), data.as_slice())),
        )
        .collect()
}

struct TorchMlp {
    store: nn::VarStore,
    optimizer: nn::Optimizer,
}

// the initial weights come from the safetensors file the proxima side wrote
fn torch_mlp(initial: &Path) -> TorchMlp {
    let store = nn::VarStore::new(Device::Cpu);
    let root = store.root();
    for (name, shape) in PARAMETERS {
        let _registered = root.zeros(name, &shape_i64(shape));
    }
    tch::no_grad(|| store.read_safetensors(initial)).expect("tch reads the initial weights");
    let optimizer = nn::Adam::default()
        .build(&store, learning_rate())
        .expect("adam builds");
    TorchMlp { store, optimizer }
}

impl TorchMlp {
    fn parameter(&self, name: &str) -> Tensor {
        self.store.variables()[name].shallow_clone()
    }

    // forward, cross-entropy against class indices, backward and the Adam update
    fn step(&mut self, image: &Tensor, labels: &Tensor) -> Tensor {
        let hidden = (image.matmul(&self.parameter("w1")) + self.parameter("b1")).relu();
        let logits = hidden.matmul(&self.parameter("w2")) + self.parameter("b2");
        let loss = logits.cross_entropy_for_logits(labels);
        self.optimizer.backward_step(&loss);
        loss
    }
}

fn write_initial_weights<T: Pod>(dir: &Path, dtype: DType, parameters: &[Vec<T>]) -> PathBuf {
    let tensors: Vec<TensorPayload<'_>> = PARAMETERS
        .iter()
        .zip(parameters)
        .map(|((name, shape), data)| TensorPayload {
            name: (*name).into(),
            dtype,
            shape: shape.iter().map(|dim| *dim as u64).collect(),
            data: bytemuck::cast_slice(data),
        })
        .collect();
    let model = SafetensorsModel {
        tensors,
        metadata: Default::default(),
    };
    let bytes = write_complete(&model).expect("proxima writes the initial weights");
    let path = dir.join("initial.safetensors");
    std::fs::write(&path, bytes).expect("initial weights write");
    path
}

fn to_tensor<T: Element>(data: &[T], shape: &[usize]) -> Tensor {
    Tensor::from_slice(data).reshape(shape_i64(shape))
}

fn bench_train_step(criterion: &mut Criterion) {
    one_thread();
    let dir = tempfile::tempdir().expect("tempdir");
    let dtype = float_dtype(dir.path());
    let program = build_training_program(dtype);
    let parameters = initial_parameters();
    let initial = write_initial_weights(dir.path(), dtype, &parameters);
    let batches = load_batches();
    let torch_images: Vec<Tensor> = batches
        .images
        .iter()
        .map(|image| to_tensor(image, &[BATCH, IN_DIM]))
        .collect();
    let torch_labels: Vec<Tensor> = batches
        .labels
        .iter()
        .map(|labels| Tensor::from_slice(labels))
        .collect();

    let mut state = initial_state(parameters.clone());
    let mut torch = torch_mlp(&initial);
    let mut proxima_losses = Vec::new();
    let mut torch_losses = Vec::new();
    for index in 0..PARITY_STEPS {
        let step = [number(index + 1)];
        let named = named_for_step(
            &batches.images[index],
            &batches.one_hot[index],
            &step,
            &state,
        );
        let (loss, next) = train_step(
            &program.ops,
            program.loss,
            &program.rebind,
            &named,
            cpu_step_binder,
        )
        .expect("proxima train_step evaluates");
        proxima_losses.push(loss);
        state = next;
        let loss = torch.step(&torch_images[index], &torch_labels[index]);
        torch_losses.push(number(loss.double_value(&[])));
    }
    assert!(
        proxima_losses.last() < proxima_losses.first(),
        "the loss falls over the parity steps"
    );
    eprintln!(
        "train_step loss: proxima {:?} .. {:?}, torch {:?} .. {:?}",
        proxima_losses.first(),
        proxima_losses.last(),
        torch_losses.first(),
        torch_losses.last()
    );
    assert_close(
        "train_step loss per step",
        &proxima_losses,
        &torch_losses,
        TRAINING_TOLERANCE_INVERSE,
    );

    let mut group = criterion.benchmark_group("torch_jobs/train_step");
    group.sample_size(30);
    let mut state = initial_state(parameters);
    let mut torch = torch_mlp(&initial);
    group.bench_function(BenchmarkId::new("proxima", TRAINING_LABEL), |bencher| {
        let mut counter = 0usize;
        bencher.iter_custom(|iterations| {
            let mut total = Duration::ZERO;
            for _ in 0..iterations {
                let index = counter % batches.images.len();
                let step = [number(counter + 1)];
                let named = named_for_step(
                    &batches.images[index],
                    &batches.one_hot[index],
                    &step,
                    &state,
                );
                let started = Instant::now();
                let (loss, next) = train_step(
                    &program.ops,
                    program.loss,
                    &program.rebind,
                    &named,
                    cpu_step_binder,
                )
                .expect("proxima train_step evaluates");
                total += started.elapsed();
                black_box(loss);
                state = next;
                counter += 1;
            }
            total
        });
    });
    group.bench_function(BenchmarkId::new("torch", TRAINING_LABEL), |bencher| {
        let mut counter = 0usize;
        bencher.iter_custom(|iterations| {
            let mut total = Duration::ZERO;
            for _ in 0..iterations {
                let index = counter % torch_images.len();
                let started = Instant::now();
                let loss = torch.step(&torch_images[index], &torch_labels[index]);
                total += started.elapsed();
                black_box(&loss);
                counter += 1;
            }
            total
        });
    });
    group.finish();
}

struct LoadedTensor<T> {
    name: String,
    shape: Vec<u64>,
    data: Vec<T>,
}

fn load_proxima<T: Pod>(path: &Path) -> Vec<LoadedTensor<T>> {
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
    T: Pod + Element + Float + Display,
{
    let torch = Tensor::read_safetensors(path).expect("tch loads");
    let proxima = load_proxima::<T>(path);
    assert_eq!(torch.len(), proxima.len(), "tensor count");
    for loaded in &proxima {
        let (_, theirs) = torch
            .iter()
            .find(|(name, _)| *name == loaded.name)
            .expect("tch has the same tensor name");
        let shape: Vec<u64> = theirs.size().iter().map(|dim| *dim as u64).collect();
        assert_eq!(shape, loaded.shape, "shape of {}", loaded.name);
        let want: Vec<T> = tensor_values(theirs);
        assert_close(&loaded.name, &loaded.data, &want, KERNEL_TOLERANCE_INVERSE);
    }
}

fn bench_weights_file<T>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    dir: &Path,
    label: &str,
    tensors: &NamedTensors<'_, T>,
) where
    T: Pod + Element + Float + Display,
{
    let path = &write_weights(dir, label, tensors);
    assert_load_parity::<T>(path);
    group.bench_function(BenchmarkId::new("proxima", label), |bencher| {
        bencher.iter(|| black_box(load_proxima::<T>(path)));
    });
    group.bench_function(BenchmarkId::new("torch", label), |bencher| {
        bencher.iter(|| black_box(Tensor::read_safetensors(path).expect("tch loads")));
    });
}

fn bench_load_weights(criterion: &mut Criterion) {
    one_thread();
    let dir = tempfile::tempdir().expect("tempdir");
    let mut group = criterion.benchmark_group("torch_jobs/load_weights");
    group.sample_size(30);
    for (label, len) in WEIGHT_LENGTHS {
        let data = values(len);
        let _witness = block(&data);
        let tensors = vec![("t", vec![len as i64], data.as_slice())];
        bench_weights_file(&mut group, dir.path(), label, &tensors);
    }
    let parameters = initial_parameters();
    let _witness = block(&parameters[0]);
    let tensors: NamedTensors<'_, _> = PARAMETERS
        .iter()
        .zip(&parameters)
        .map(|((name, shape), data)| (*name, shape_i64(shape), data.as_slice()))
        .collect();
    bench_weights_file(&mut group, dir.path(), TRAINING_LABEL, &tensors);
    group.finish();
}

criterion_group!(
    benches,
    bench_tensor_math,
    bench_train_step,
    bench_load_weights
);
criterion_main!(benches);
