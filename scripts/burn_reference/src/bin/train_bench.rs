//! burn arm of the "Train with autodiff" lane: one Adam training step on the
//! same 784-128-10 MLP, batch 32, real MNIST train digits that
//! `proxima-autograd/benches/train_step_lane.rs` times, on burn's `NdArray`
//! backend wrapped in `Autodiff` (burn built without rayon or SIMD, see
//! Cargo.toml and `mnist_bench.rs`).
//!
//! usage: `train_bench [warmup_steps] [measured_steps]` (defaults 20 and 100,
//! the proxima bench's own counts). env: `PROXIMA_MNIST_DIR` (idx files, as
//! `mnist_bench`), `PROXIMA_TRAIN_PARITY_DIR` (initial weights and proxima's
//! per-step losses, written by the proxima bench in its parity-writer mode).
//!
//! the timed window is one optimizer step, the window `train_step_lane.rs`
//! times around `train_step`: bind the batch (here: build the x and y tensors
//! from the batch slices), forward, loss, backward, Adam update of every
//! parameter, and read the loss back on the host.

use std::env::{args, var_os};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use burn::backend::Autodiff;
use burn::backend::ndarray::NdArray;
use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams, LearningRate, Optimizer};
use burn::tensor::Tensor;
use burn::tensor::activation::{log_softmax, relu};
use burn::tensor::backend::Backend as BackendTrait;

type Inner = NdArray;
type Backend = Autodiff<Inner>;
type Real = <Inner as BackendTrait>::FloatElem;
type Device = <Backend as BackendTrait>::Device;

const DATASET_ENV: &str = "PROXIMA_MNIST_DIR";
const PARITY_ENV: &str = "PROXIMA_TRAIN_PARITY_DIR";
const BURN_REV: &str = "993e212d";
const IN_DIM: usize = 28 * 28;
const HIDDEN_DIM: usize = 128;
const OUT_DIM: usize = 10;
const BATCH: usize = 32;
const TRAIN_EXAMPLES: usize = 4096;
const LEARNING_RATE: LearningRate = 0.001;
const BETA_1: Real = 0.9;
const BETA_2: Real = 0.999;
const EPSILON: Real = 1e-8;
const DEFAULT_WARMUP_STEPS: usize = 20;
const DEFAULT_MEASURED_STEPS: usize = 100;
const NOT_RECORDED: &str = "not recorded";
const NANOS_PER_MILLI: Real = 1e6;

#[derive(Module, Debug)]
struct Mlp<B: BackendTrait> {
    hidden: Linear<B>,
    output: Linear<B>,
}

impl<B: BackendTrait> Mlp<B> {
    fn forward(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
        self.output.forward(relu(self.hidden.forward(input)))
    }
}

struct Batch {
    images: Vec<Real>,
    one_hot: Vec<Real>,
}

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(
        var_os(name)
            .unwrap_or_else(|| panic!("{name} is not set: export it before running this bench")),
    )
}

fn command_line(program: &str, arguments: &[&str]) -> String {
    Command::new(program)
        .args(arguments)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .filter(|text| !text.is_empty())
        .unwrap_or_else(|| NOT_RECORDED.to_string())
}

fn host_model() -> String {
    let mac = command_line("sysctl", &["-n", "machdep.cpu.brand_string"]);
    if mac != NOT_RECORDED {
        return mac;
    }
    fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|text| {
            text.lines()
                .find(|line| line.starts_with("model name"))
                .and_then(|line| line.split_once(':'))
                .map(|(_, name)| name.trim().to_string())
        })
        .unwrap_or_else(|| NOT_RECORDED.to_string())
}

fn idx_header(bytes: &[u8]) -> (usize, Vec<usize>) {
    let dimension_count = bytes[3] as usize;
    let item_count = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let mut extents = Vec::with_capacity(dimension_count - 1);
    for axis in 1..dimension_count {
        let offset = 4 + axis * 4;
        extents.push(u32::from_be_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]) as usize);
    }
    (item_count, extents)
}

fn load_normalized_images(path: &Path, limit: usize) -> Vec<Real> {
    let bytes = fs::read(path).expect("read idx3 image file");
    let (item_count, extents) = idx_header(&bytes);
    let pixel_count = extents.iter().product::<usize>();
    let take = item_count.min(limit);
    let header_length = 4 + extents.len() * 4 + 4;
    bytes[header_length..header_length + take * pixel_count]
        .iter()
        .map(|&pixel| ((Real::from(pixel) / 255.0) - 0.1307) / 0.3081)
        .collect()
}

fn load_one_hot_labels(path: &Path, limit: usize) -> Vec<Real> {
    let bytes = fs::read(path).expect("read idx1 label file");
    let (item_count, _extents) = idx_header(&bytes);
    let take = item_count.min(limit);
    let mut one_hot = vec![0.0; take * OUT_DIM];
    for (index, &label) in bytes[8..8 + take].iter().enumerate() {
        one_hot[index * OUT_DIM + label as usize] = 1.0;
    }
    one_hot
}

fn load_batches() -> Vec<Batch> {
    let dataset = env_path(DATASET_ENV);
    let images = load_normalized_images(
        &dataset.join("train/train-images-idx3-ubyte"),
        TRAIN_EXAMPLES,
    );
    let one_hot = load_one_hot_labels(
        &dataset.join("train/train-labels-idx1-ubyte"),
        TRAIN_EXAMPLES,
    );
    (0..TRAIN_EXAMPLES / BATCH)
        .map(|index| Batch {
            images: images[index * BATCH * IN_DIM..(index + 1) * BATCH * IN_DIM].to_vec(),
            one_hot: one_hot[index * BATCH * OUT_DIM..(index + 1) * BATCH * OUT_DIM].to_vec(),
        })
        .collect()
}

fn read_values(path: &Path) -> Vec<Real> {
    fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("read {path:?}: {error}"))
        .lines()
        .map(|line| {
            line.trim()
                .parse::<Real>()
                .unwrap_or_else(|error| panic!("parse {line:?} in {path:?}: {error}"))
        })
        .collect()
}

fn read_exact_values(path: &Path, expected: usize) -> Vec<Real> {
    let values = read_values(path);
    assert_eq!(
        values.len(),
        expected,
        "{path:?} holds {} values, expected {expected}",
        values.len()
    );
    values
}

fn load_layer(
    directory: &Path,
    names: (&str, &str),
    dims: (usize, usize),
    device: &Device,
) -> Linear<Backend> {
    let (input_dim, output_dim) = dims;
    let weight = read_exact_values(
        &directory.join(format!("{}.txt", names.0)),
        input_dim * output_dim,
    );
    let bias = read_exact_values(&directory.join(format!("{}.txt", names.1)), output_dim);
    let mut layer = LinearConfig::new(input_dim, output_dim).init::<Backend>(device);
    layer.weight = Param::from_tensor(
        Tensor::<Backend, 1>::from_floats(weight.as_slice(), device)
            .reshape([input_dim, output_dim]),
    );
    layer.bias = Some(Param::from_tensor(Tensor::<Backend, 1>::from_floats(
        bias.as_slice(),
        device,
    )));
    layer
}

fn load_model(directory: &Path, device: &Device) -> Mlp<Backend> {
    Mlp {
        hidden: load_layer(directory, ("w1", "b1"), (IN_DIM, HIDDEN_DIM), device),
        output: load_layer(directory, ("w2", "b2"), (HIDDEN_DIM, OUT_DIM), device),
    }
}

fn train_step<O: Optimizer<Mlp<Backend>, Backend>>(
    model: Mlp<Backend>,
    optimizer: &mut O,
    batch: &Batch,
    device: &Device,
) -> (Mlp<Backend>, Real) {
    let input =
        Tensor::<Backend, 1>::from_floats(batch.images.as_slice(), device).reshape([BATCH, IN_DIM]);
    let target = Tensor::<Backend, 1>::from_floats(batch.one_hot.as_slice(), device)
        .reshape([BATCH, OUT_DIM]);
    let log_probabilities = log_softmax(model.forward(input), 1);
    let loss = (target * log_probabilities).sum().neg() / (BATCH as Real);
    let loss_value = loss.clone().into_scalar();
    let gradients = GradientsParams::from_grads(loss.backward(), &model);
    (optimizer.step(LEARNING_RATE, model, gradients), loss_value)
}

fn percentile(sorted: &[Duration], permille: usize) -> Real {
    sorted[((sorted.len() - 1) * permille + 500) / 1000].as_nanos() as Real / NANOS_PER_MILLI
}

fn report_parity(directory: &Path, burn_losses: &[Real]) {
    let proxima_losses = read_values(&directory.join("losses.txt"));
    let compared = proxima_losses.len().min(burn_losses.len());
    assert!(
        compared > 0,
        "no steps to compare: proxima wrote {} losses, burn ran {}",
        proxima_losses.len(),
        burn_losses.len()
    );
    let (worst_step, worst_diff) = proxima_losses
        .iter()
        .zip(burn_losses)
        .take(compared)
        .map(|(proxima, burn)| (proxima - burn).abs())
        .enumerate()
        .fold(
            (0, 0.0),
            |worst, current| if current.1 > worst.1 { current } else { worst },
        );
    println!(
        "burn_train: PARITY steps={compared} max_abs_diff={worst_diff:e} at_step={worst_step} proxima_first={:e} burn_first={:e}",
        proxima_losses[0], burn_losses[0]
    );
}

fn report_summary(per_step: &[Duration], measured_losses: &[Real]) {
    let quarter = (measured_losses.len() / 4).max(1);
    let first_quarter = measured_losses[..quarter].iter().sum::<Real>() / quarter as Real;
    let last_quarter = measured_losses[measured_losses.len() - quarter..]
        .iter()
        .sum::<Real>()
        / quarter as Real;
    let mut sorted = per_step.to_vec();
    sorted.sort_unstable();
    let samples: Vec<Real> = sorted
        .iter()
        .map(|step| step.as_nanos() as Real / NANOS_PER_MILLI)
        .collect();
    let mean = samples.iter().sum::<Real>() / samples.len() as Real;
    let variance = samples
        .iter()
        .map(|sample| (sample - mean).powi(2))
        .sum::<Real>()
        / samples.len() as Real;
    println!(
        "burn_train: SUMMARY steps={} p50_ms={:.4} p95_ms={:.4} mean_ms={mean:.4} cov_pct={:.2} first_quarter_loss={first_quarter:.4} last_quarter_loss={last_quarter:.4}",
        sorted.len(),
        percentile(&sorted, 500),
        percentile(&sorted, 950),
        variance.sqrt() / mean * 100.0,
    );
}

fn main() {
    let warmup_steps = args()
        .nth(1)
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(DEFAULT_WARMUP_STEPS);
    let measured_steps = args()
        .nth(2)
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(DEFAULT_MEASURED_STEPS);
    let parity_dir = env_path(PARITY_ENV);
    let batches = load_batches();
    assert!(
        measured_steps > 0,
        "no measured steps requested (N==0 is RED)"
    );
    assert!(
        batches.len() >= warmup_steps + measured_steps,
        "need {} distinct real batches, got {}",
        warmup_steps + measured_steps,
        batches.len()
    );

    println!(
        "burn_train: header date={} host=\"{}\" commit={} burn_rev={BURN_REV} backend=Autodiff<NdArray> threads=1 mlp={IN_DIM}-{HIDDEN_DIM}-{OUT_DIM} batch={BATCH} optimizer=adam lr={LEARNING_RATE} beta1={BETA_1} beta2={BETA_2} epsilon={EPSILON:e} warmup={warmup_steps} measured={measured_steps} build={}",
        command_line("date", &["-u", "+%Y-%m-%d"]),
        host_model(),
        command_line("git", &["rev-parse", "HEAD"]),
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
    );

    let device = Device::default();
    let mut model = load_model(&parity_dir, &device);
    let mut optimizer = AdamConfig::new()
        .with_beta_1(BETA_1)
        .with_beta_2(BETA_2)
        .with_epsilon(EPSILON)
        .init::<Backend, Mlp<Backend>>();

    let mut losses: Vec<Real> = Vec::with_capacity(warmup_steps + measured_steps);
    for (step, batch) in batches[..warmup_steps].iter().enumerate() {
        let (next_model, loss_value) = train_step(model, &mut optimizer, batch, &device);
        model = next_model;
        losses.push(loss_value);
        println!("burn_train: step={step} phase=warmup loss={loss_value:e}");
    }

    let mut per_step: Vec<Duration> = Vec::with_capacity(measured_steps);
    for (offset, batch) in batches[warmup_steps..warmup_steps + measured_steps]
        .iter()
        .enumerate()
    {
        let start = Instant::now();
        let (next_model, loss_value) = train_step(model, &mut optimizer, batch, &device);
        per_step.push(start.elapsed());
        model = next_model;
        losses.push(loss_value);
        println!(
            "burn_train: step={} phase=measured loss={loss_value:e} ns={}",
            warmup_steps + offset,
            per_step[offset].as_nanos()
        );
    }

    assert!(
        losses.iter().all(|loss| loss.is_finite()),
        "loss went non-finite: {losses:?}"
    );
    report_parity(&parity_dir, &losses);
    report_summary(&per_step, &losses[warmup_steps..]);
}
