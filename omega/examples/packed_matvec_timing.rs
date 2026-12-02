//! Wall-clock timing of a packed-weight contraction through the public plan/execute entry points
//! on `Engine::Gpu`, driver selectable via `--driver <cuda|metal>` (default `cuda`):
//! `Input(weight) x Input(activation) -> Multiply -> Reduce Add` (the matmul shape of
//! `docs/omega/08-the-ir.md` section 3), one token, a `[ROWS, DEPTH]` packed weight.
//!
//! Formats come from the command line by name; no format is spelled here. The activation dtype is
//! the run's [`Numerics`] activation format and the activation values take their element type from
//! the codec entry points they are handed to. The weight leaf is typed as the packed-byte carrier,
//! read by its canonical name like every other omega example types a packed leaf.
//!
//! `cargo run -p proxima-omega --release --no-default-features --features std,cpu,cuda-driver,instrument --example packed_matvec_timing -- [--driver <cuda|metal>] [--k <depth>] [--fixtures <dir>] [--activation-quantization] [--source [--sms <n>]] <format>...`
//!
//! One line per format: `name rows k median_us p10_us p90_us kernel median_us p10_us p90_us` over
//! [`TIMED_RUNS`] executes after [`WARMUP_RUNS`] warm-up executes (the first uploads the resident
//! weight); a format with no fixture and no encoder prints `name no encoder`. The first three
//! times are the whole execute (activation upload, kernel, readback); the `kernel` times are the
//! summed CUDA-event time of the plan's launches from `execute_plan_named_cuda_op_timed`, the same
//! kernel-only quantity llama.cpp's `test-backend-ops perf` times, over [`TIMED_RUNS`] more
//! executes; without the `cuda-driver` + `instrument` features that route is absent and the line
//! ends `kernel n/a`.
//! `--k` sets the reduction depth (default [`DEFAULT_DEPTH`]). The weight leaf and its resident
//! name are the format's own name, so one process times several formats.
//!
//! Weight bytes: with `--fixtures <dir>` (`proxima-numeric/tests/fixtures/llama_dequant`) a format
//! the manifest lists is the fixture's llama.cpp blocks tiled to `[ROWS, DEPTH]`, so two trees time
//! identical bytes; any other format is encoded from [`WEIGHT_SEED`] levels.
//!
//! `--source` prints the emitted CUDA text of the format's matvec instead of timing it, with no
//! device (the same bind `plan_named` runs, then `emit_cuda_on_device` for `--sms` multiprocessors).
//! `--source` and `--sms` are CUDA-only: a build without `cuda-driver` prints `name source n/a
//! (cuda only)` instead. Timing uses only APIs present at both origin main 088ad49 and this branch;
//! `--source` calls `probe_bound_graph` and `emit_cuda_on_device`, whose signatures differ across
//! the two trees (the packed-operand table), so `emit_source` is the one function a tree edits.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

#[cfg(all(feature = "cuda-driver", feature = "instrument"))]
use omega::backend::execute_plan_named_cuda_op_timed;
use omega::backend::{Engine, GpuDriver, Plan, execute_plan_named_with_resident_names, mark_resident, plan_named};
#[cfg(all(feature = "metal", target_os = "macos", feature = "instrument"))]
use omega::backend::execute_plan_named_metal_op_timed;
#[cfg(feature = "cuda-driver")]
use omega::cuda::{executes_on, target::Target};
#[cfg(feature = "cuda-driver")]
use omega::cuda_driver::probe_bound_graph;
#[cfg(feature = "cuda-driver")]
use omega::{EmitDevice, emit_cuda_on_device};
use proxima_numeric::encode::encode_blocks;
use proxima_numeric::float_layout::FloatLayout;
use proxima_numeric::format::NumericFormat;
use proxima_numeric::format_codec::FormatCodec;
use proxima_numeric::numerics::Numerics;
use proxima_numeric::{DType, NumericPolicy};
use proxima_tensor::{Extent, IndexMap, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp, append, projection};

const ROWS: u32 = 4096;
const DEFAULT_DEPTH: u32 = 4096;
const WARMUP_RUNS: usize = 5;
const TIMED_RUNS: usize = 50;
const WEIGHT_SEED: u64 = 0x5EED_0001;
const ACTIVATION_SEED: u64 = 0x5EED_0002;
const BYTE_CARRIER_NAME: &str = "uint8";
const HEADER: &str = "# median_us p10_us p90_us per execute: activation upload + kernel + readback; the weight is resident, uploaded once in warm-up; then `kernel` median_us p10_us p90_us: summed CUDA-event kernel time";

fn build_program(byte_carrier: DType, compute: DType, weight_name: &str, depth: u32) -> (Vec<Op>, NodeId) {
    let mut program = Vec::new();
    let mut input = |dtype, rows: u32, name: &str| {
        append(
            &mut program,
            Op::Input { dtype, shape: vec![Extent::Static(rows), Extent::Static(depth)], name: Some(name.into()) },
        )
    };
    let weight = input(byte_carrier, ROWS, weight_name);
    let activation = input(compute, 1, "activation");
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: compute,
            body: ScalarOp::Multiply,
            operands: vec![
                (weight, IndexMap::Affine(projection(3, &[0, 2]))),
                (activation, IndexMap::Affine(projection(3, &[1, 2]))),
            ],
            name: None,
        },
    );
    let sum = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: compute,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: Some("packed_contraction".into()),
        }),
    );
    (program, sum)
}

fn deterministic_levels(seed: u64, count: usize) -> Vec<i8> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut mixed = state;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((mixed ^ (mixed >> 31)) >> 56) as i8
        })
        .collect()
}

fn micros_text(duration: Duration) -> String {
    let nanos = duration.as_nanos();
    format!("{}.{:03}", nanos / 1000, nanos % 1000)
}

fn percentile(sorted: &[Duration], percent: usize) -> Duration {
    sorted[(sorted.len() * percent / 100).min(sorted.len() - 1)]
}

fn fixture_blocks(dir: &Path, format: &NumericFormat) -> Option<Vec<u8>> {
    let manifest = fs::read_to_string(dir.join("manifest.tsv")).ok()?;
    let listed = manifest
        .lines()
        .skip(1)
        .filter_map(|line| line.split('\t').next())
        .find(|row| NumericFormat::from_name(&row.to_ascii_lowercase()).as_ref() == Some(format))?;
    fs::read(dir.join(format!("{listed}.bin"))).ok()
}

fn tiled(fixture: &[u8], packed_len: usize) -> Option<Vec<u8>> {
    (!fixture.is_empty() && packed_len.is_multiple_of(fixture.len())).then(|| fixture.iter().copied().cycle().take(packed_len).collect())
}

fn encoded_weight(format: &NumericFormat, packed_len: usize, depth: u32) -> Option<Vec<u8>> {
    let weights: Vec<_> = deterministic_levels(WEIGHT_SEED, (ROWS * depth) as usize).into_iter().map(Into::into).collect();
    let mut bytes = vec![0; packed_len];
    let encoded = encode_blocks(format, &weights, &mut bytes).is_ok()
        || FormatCodec::for_format(format)
            .filter(FormatCodec::can_encode)
            .is_some_and(|codec| codec.encode(&weights, &mut bytes).is_ok());
    encoded.then_some(bytes)
}

fn weight_bytes(format: &NumericFormat, fixtures: Option<&Path>, depth: u32) -> Option<Vec<u8>> {
    let packed_len = format.packed_len((ROWS * depth) as usize)?;
    fixtures
        .and_then(|dir| fixture_blocks(dir, format))
        .and_then(|fixture| tiled(&fixture, packed_len))
        .or_else(|| encoded_weight(format, packed_len, depth))
}

#[cfg(all(feature = "cuda-driver", feature = "instrument"))]
fn kernel_samples(plan: &mut Plan, named: &[(&str, QuantizedBlock<'_>)], resident: &BTreeSet<&str>) -> Result<Vec<Duration>, String> {
    let mut samples = Vec::with_capacity(TIMED_RUNS);
    for _ in 0..TIMED_RUNS {
        let (_, timings) = execute_plan_named_cuda_op_timed(plan, named, Some(resident)).map_err(|error| error.to_string())?;
        samples.push(Duration::from_nanos(timings.iter().map(|timing| timing.gpu_ns).sum()));
    }
    samples.sort();
    Ok(samples)
}

#[cfg(all(feature = "cuda-driver", feature = "instrument"))]
fn kernel_text(plan: &mut Plan, named: &[(&str, QuantizedBlock<'_>)], resident: &BTreeSet<&str>) -> String {
    match kernel_samples(plan, named, resident) {
        Ok(samples) => format!(
            "kernel {} {} {}",
            micros_text(percentile(&samples, 50)),
            micros_text(percentile(&samples, 10)),
            micros_text(percentile(&samples, 90))
        ),
        Err(error) => format!("kernel error: {error}"),
    }
}

#[cfg(not(all(feature = "cuda-driver", feature = "instrument")))]
fn kernel_text(_plan: &mut Plan, _named: &[(&str, QuantizedBlock<'_>)], _resident: &BTreeSet<&str>) -> String {
    String::from("kernel n/a")
}

#[cfg(feature = "cuda-driver")]
fn emit_source(name: &str, program: &[Op], root: NodeId, named: &[(&str, QuantizedBlock<'_>)], options: &Options) {
    let policy = options.policy();
    let sms = options.sms;
    let device = EmitDevice { multiprocessors: sms };
    let facts = executes_on(&Target::CUDA, device);
    let bound = match probe_bound_graph(program, &[], &[root], named, policy, None, &facts) {
        Ok(bound) => bound,
        Err(error) => {
            println!("{name} bind error: {error}");
            return;
        }
    };
    for (index, op) in bound.iter().enumerate() {
        match emit_cuda_on_device(op, policy, device) {
            Ok(kernel) => println!("// {name} op{index} entry={} grid={:?}\n{}", kernel.entry, kernel.grid, kernel.source),
            Err(error) => println!("{name} op{index} emit error: {error}"),
        }
    }
}

#[cfg(not(feature = "cuda-driver"))]
fn emit_source(name: &str, _program: &[Op], _root: NodeId, _named: &[(&str, QuantizedBlock<'_>)], _options: &Options) {
    println!("{name} source n/a (cuda only)");
}

fn time_format(name: &str, format: NumericFormat, byte_carrier: DType, compute: DType, options: &Options) {
    let weight_name = format.name().unwrap_or(name);
    let depth = options.depth;
    let activation: Vec<_> = deterministic_levels(ACTIVATION_SEED, depth as usize).into_iter().map(Into::into).collect();
    let (program, root) = build_program(byte_carrier, compute, weight_name, depth);
    if options.source {
        let named = [
            (weight_name, QuantizedBlock::Packed { codec: format, bytes: &[] }),
            ("activation", QuantizedBlock::from(&activation[..])),
        ];
        emit_source(name, &program, root, &named, options);
        return;
    }
    let Some(weight_bytes) = weight_bytes(&format, options.fixtures.as_deref(), depth) else {
        println!("{name} no encoder");
        return;
    };
    let named = [
        (weight_name, QuantizedBlock::Packed { codec: format, bytes: &weight_bytes }),
        ("activation", QuantizedBlock::from(&activation[..])),
    ];
    let policy = options.policy();
    let mut plan = match plan_named(Engine::Gpu, Some(options.driver), &program, &[], &named, &[root], policy) {
        Ok(plan) => plan,
        Err(error) => {
            println!("{name} plan error: {error}");
            return;
        }
    };
    let resident = BTreeSet::from([weight_name]);
    if options.resident {
        mark_resident(&mut plan, &resident);
    }
    #[cfg(all(feature = "metal", target_os = "macos", feature = "instrument"))]
    if options.metal_op_timed {
        match execute_plan_named_metal_op_timed(&plan, &named, None) {
            Ok((_, timings)) => {
                let kernel_us = timings.iter().map(|timing| timing.gpu_ns).sum::<u64>() / 1000;
                println!("{name} op_timed_kernel_us {kernel_us} ops={}", timings.len());
                for timing in &timings {
                    println!("{name} op node={:?} kind={} gpu_ns={} operand_bytes={} packed_kernel={} row_block={:?}", timing.node, timing.kind, timing.gpu_ns, timing.operand_bytes, timing.packed_kernel_variant, timing.packed_row_block_rejection);
                }
            }
            Err(error) => println!("{name} op_timed error: {error}"),
        }
    }
    let mut samples = Vec::with_capacity(TIMED_RUNS);
    for run in 0..WARMUP_RUNS + TIMED_RUNS {
        let started = Instant::now();
        if let Err(error) = execute_plan_named_with_resident_names(&mut plan, &named, Some(&resident), None) {
            println!("{name} execute error: {error}");
            return;
        }
        if run >= WARMUP_RUNS {
            samples.push(started.elapsed());
        }
    }
    samples.sort();
    let (median, low, high) = (percentile(&samples, 50), percentile(&samples, 10), percentile(&samples, 90));
    let kernel = kernel_text(&mut plan, &named, &resident);
    println!("{name} {ROWS} {depth} {} {} {} {kernel}", micros_text(median), micros_text(low), micros_text(high));
}

struct Options {
    fixtures: Option<PathBuf>,
    source: bool,
    activation_quantization: bool,
    resident: bool,
    metal_op_timed: bool,
    depth: u32,
    driver: GpuDriver,
    #[cfg(feature = "cuda-driver")]
    sms: u32,
}

impl Options {
    fn policy(&self) -> NumericPolicy {
        NumericPolicy::llama_relaxed().with_activation_quantization(self.activation_quantization)
    }
}

fn default_driver() -> GpuDriver {
    #[cfg(feature = "cuda-driver")]
    {
        GpuDriver::Cuda
    }
    #[cfg(not(feature = "cuda-driver"))]
    {
        GpuDriver::Metal
    }
}

fn parse_driver(name: &str) -> Result<GpuDriver, String> {
    match name {
        "metal" => Ok(GpuDriver::Metal),
        "cuda" => {
            #[cfg(feature = "cuda-driver")]
            {
                Ok(GpuDriver::Cuda)
            }
            #[cfg(not(feature = "cuda-driver"))]
            {
                Err("driver cuda is cuda only".into())
            }
        }
        _ => Err(format!("unknown driver {name}")),
    }
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<(Options, Vec<String>), String> {
    let mut options = Options {
        fixtures: None,
        source: false,
        activation_quantization: false,
        resident: false,
        metal_op_timed: false,
        depth: DEFAULT_DEPTH,
        driver: default_driver(),
        #[cfg(feature = "cuda-driver")]
        sms: 0,
    };
    let mut names = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--source" => options.source = true,
            "--activation-quantization" => options.activation_quantization = true,
            "--resident" => options.resident = true,
            "--metal-op-timed" => options.metal_op_timed = true,
            "--fixtures" => options.fixtures = Some(args.next().ok_or("--fixtures needs a directory")?.into()),
            "--driver" => {
                let name = args.next().ok_or("--driver needs cuda or metal")?;
                options.driver = parse_driver(&name)?;
            }
            "--sms" => {
                #[cfg(feature = "cuda-driver")]
                {
                    options.sms = args.next().and_then(|count| count.parse().ok()).ok_or("--sms needs a count")?;
                }
                #[cfg(not(feature = "cuda-driver"))]
                {
                    return Err("--sms is cuda only".into());
                }
            }
            "--k" => options.depth = args.next().and_then(|depth| depth.parse().ok()).filter(|depth| *depth > 0).ok_or("--k needs a depth")?,
            flag if flag.starts_with("--") => return Err(format!("unknown flag {flag}")),
            _ => names.push(arg),
        }
    }
    Ok((options, names))
}

fn main() -> ExitCode {
    let (options, names) = match parse_args(std::env::args().skip(1)) {
        Ok(parsed) => parsed,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::from(2);
        }
    };
    let Some(byte_carrier) = FloatLayout::from_name(BYTE_CARRIER_NAME).and_then(|layout| NumericFormat::Scalar(layout).to_dtype()) else {
        eprintln!("no layout named {BYTE_CARRIER_NAME}");
        return ExitCode::FAILURE;
    };
    let Some(compute) = Numerics::default().activation.to_dtype() else {
        eprintln!("the run's activation format has no dtype");
        return ExitCode::FAILURE;
    };
    if names.is_empty() {
        eprintln!("usage: packed_matvec_timing [--driver <cuda|metal>] [--k <depth>] [--fixtures <dir>] [--activation-quantization] [--source [--sms <n>]] <format-name>...");
        return ExitCode::from(2);
    }
    if !options.source {
        println!("{HEADER}");
    }
    for name in &names {
        match NumericFormat::from_name(name) {
            Some(format) => time_format(name, format, byte_carrier, compute, &options),
            None => println!("{name} unknown format"),
        }
    }
    ExitCode::SUCCESS
}
