//! GPU-time crossover of a packed format's multi-row contraction against R single-row evaluations,
//! on synthetic weights through the public plan/execute entry points (LB-d1, PROXNUM-775). The
//! driver is the platform's default ([`GpuDriver::for_target`]); no backend is named.
//!
//! For each R the multi arm is one `[R, depth]` activation against a `[ROWS, depth]` packed weight;
//! the single arm is R executes of the same weight against a `[1, depth]` activation, their
//! per-op GPU times summed. Both arms read the op-timed kernel nanoseconds (`gpu_ns`), so the weight
//! upload and the readback are outside the figure. The multi arm is whatever `lower` picks for R
//! tokens: the generic multi-row body below the format's tiled minimum, the tiled body at or above
//! it (`[tiled_gemm] min_tokens`, or `early_min_tokens` for the formats in `early_formats`).
//!
//! `cargo run -p proxima-omega --release --features instrument --example q4k_multi_row_crossover -- --format <name> [--k <depth>] [--rows <n>] [--rounds <n>] <R>...`
//!
//! The format comes from the command line by name; no format is spelled here.
//! One line per R: `R multi_us multi_cov_permille single_sum_us single_cov_permille ratio_permille
//! variant form allocs`. `ratio_permille` is 1000 * multi / single_sum: above 1000 the multi-row
//! path is slower than R single-row evaluations. CoV is over `--rounds` rounds (default 5); each
//! round is the median of [`ROUND_EXECUTES`] executes (multi) or the sum of R executes (single).
//! `allocs` is the host allocation count of one multi execute, from a counting global allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeSet;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};

use omega::backend::{
    Engine, GpuDriver, Plan, execute_plan_named_op_timed, mark_resident, plan_named,
};
use proxima_numeric::encode::encode_blocks;
use proxima_numeric::float_layout::FloatLayout;
use proxima_numeric::format::NumericFormat;
use proxima_numeric::numerics::Numerics;
use proxima_numeric::{DType, NumericPolicy};
use proxima_tensor::{
    Extent, IndexMap, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp, append,
    projection,
};

struct CountingAllocator;

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

// SAFETY: forwards every call to the system allocator unchanged and only counts them
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static COUNTER: CountingAllocator = CountingAllocator;

const DEFAULT_ROWS: u32 = 4096;
const DEFAULT_DEPTH: u32 = 4096;
const DEFAULT_ROUNDS: usize = 5;
const WARMUP_EXECUTES: usize = 5;
const ROUND_EXECUTES: usize = 21;
const WEIGHT_SEED: u64 = 0x5EED_0001;
const ACTIVATION_SEED: u64 = 0x5EED_0002;
const BYTE_CARRIER_NAME: &str = "uint8";
const WEIGHT_NAME: &str = "packed_weight";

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

fn build_program(
    byte_carrier: DType,
    compute: DType,
    rows: u32,
    depth: u32,
    tokens: u32,
    feature_major: bool,
) -> (Vec<Op>, NodeId) {
    let (weight_axes, activation_axes): (&[u16], &[u16]) = if feature_major {
        (&[0, 2], &[1, 2])
    } else {
        (&[1, 2], &[0, 2])
    };
    let mut program = Vec::new();
    let mut input = |dtype, extent: u32, name: &str| {
        append(
            &mut program,
            Op::Input {
                dtype,
                shape: vec![Extent::Static(extent), Extent::Static(depth)],
                name: Some(name.into()),
            },
        )
    };
    let weight = input(byte_carrier, rows, WEIGHT_NAME);
    let activation = input(compute, tokens, "activation");
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: compute,
            body: ScalarOp::Multiply,
            operands: vec![
                (weight, IndexMap::Affine(projection(3, weight_axes))),
                (activation, IndexMap::Affine(projection(3, activation_axes))),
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

struct Measurement {
    gpu_ns: u64,
    variant: &'static str,
    form: String,
    allocations: u64,
}

struct Case<'a, Element> {
    plan: Plan,
    format: NumericFormat,
    weight: &'a [u8],
    activation: Vec<Element>,
}

impl<Element> Case<'_, Element>
where
    for<'any> QuantizedBlock<'any>: From<&'any [Element]>,
{
    fn execute(&mut self) -> Result<Measurement, String> {
        let named = [
            (
                WEIGHT_NAME,
                QuantizedBlock::Packed {
                    codec: self.format,
                    bytes: self.weight,
                },
            ),
            ("activation", QuantizedBlock::from(&self.activation[..])),
        ];
        let before = ALLOCATIONS.load(Ordering::Relaxed);
        let (_, timings) = execute_plan_named_op_timed(&mut self.plan, &named, None)
            .map_err(|error| error.to_string())?;
        let allocations = ALLOCATIONS.load(Ordering::Relaxed) - before;
        let contraction = timings
            .iter()
            .find(|timing| timing.packed_codec.is_some())
            .ok_or("no op carried the packed codec")?;
        Ok(Measurement {
            gpu_ns: timings.iter().map(|timing| timing.gpu_ns).sum(),
            variant: contraction.packed_kernel_variant,
            form: format!(
                "{:?}/tokens={:?}/row_block={:?}",
                contraction.contraction_form,
                contraction.token_total,
                contraction.packed_row_block_rejection
            ),
            allocations,
        })
    }
}

fn median(values: &[u64]) -> u64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    sorted[sorted.len() / 2]
}

fn cov_permille(values: &[u64]) -> u64 {
    let count = values.len() as u128;
    let mean = values.iter().map(|&value| u128::from(value)).sum::<u128>() / count;
    let squares = values
        .iter()
        .map(|&value| u128::from(value).abs_diff(mean).pow(2))
        .sum::<u128>()
        / count;
    (1000 * squares.isqrt() / mean.max(1)) as u64
}

struct Options {
    format: String,
    rows: u32,
    depth: u32,
    rounds: usize,
    feature_major: bool,
    counts: Vec<u32>,
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    let mut options = Options {
        format: String::new(),
        rows: DEFAULT_ROWS,
        depth: DEFAULT_DEPTH,
        rounds: DEFAULT_ROUNDS,
        feature_major: false,
        counts: Vec::new(),
    };
    while let Some(arg) = args.next() {
        let mut count = |name: &str| -> Result<u32, String> {
            args.next()
                .and_then(|text| text.parse().ok())
                .filter(|parsed| *parsed > 0)
                .ok_or_else(|| format!("{name} needs a positive count"))
        };
        match arg.as_str() {
            "--k" => options.depth = count("--k")?,
            "--rows" => options.rows = count("--rows")?,
            "--rounds" => options.rounds = count("--rounds")? as usize,
            "--format" => options.format = args.next().ok_or("--format needs a name")?,
            "--feature-major" => options.feature_major = true,
            flag if flag.starts_with("--") => return Err(format!("unknown flag {flag}")),
            tokens => options.counts.push(
                tokens
                    .parse()
                    .map_err(|_| format!("{tokens} is not a row count"))?,
            ),
        }
    }
    if options.format.is_empty() || options.counts.is_empty() {
        return Err("usage: q4k_multi_row_crossover --format <name> [--k <depth>] [--rows <n>] [--rounds <n>] <R>...".into());
    }
    Ok(options)
}

fn make_case<'a, Element: From<i8>>(
    format: NumericFormat,
    weight: &'a [u8],
    carrier: DType,
    compute: DType,
    options: &Options,
    tokens: u32,
) -> Result<Case<'a, Element>, String>
where
    for<'any> QuantizedBlock<'any>: From<&'any [Element]>,
{
    let activation: Vec<Element> =
        deterministic_levels(ACTIVATION_SEED, (tokens * options.depth) as usize)
            .into_iter()
            .map(Into::into)
            .collect();
    let (program, root) = build_program(
        carrier,
        compute,
        options.rows,
        options.depth,
        tokens,
        options.feature_major,
    );
    let named = [
        (
            WEIGHT_NAME,
            QuantizedBlock::Packed {
                codec: format,
                bytes: weight,
            },
        ),
        ("activation", QuantizedBlock::from(&activation[..])),
    ];
    let mut plan = plan_named(
        Engine::Gpu,
        None,
        &program,
        &[],
        &named,
        &[root],
        NumericPolicy::llama_relaxed(),
    )
    .map_err(|error| error.to_string())?;
    mark_resident(&mut plan, &BTreeSet::from([WEIGHT_NAME]));
    Ok(Case {
        plan,
        format,
        weight,
        activation,
    })
}

fn measure<Element>(
    multi: &mut Case<'_, Element>,
    single: &mut Case<'_, Element>,
    tokens: u32,
    rounds: usize,
) -> Result<String, String>
where
    for<'any> QuantizedBlock<'any>: From<&'any [Element]>,
{
    for _ in 0..WARMUP_EXECUTES {
        multi.execute()?;
        single.execute()?;
    }
    let (mut multi_rounds, mut single_rounds) = (Vec::new(), Vec::new());
    let mut last = None;
    for _ in 0..rounds {
        let mut samples = Vec::with_capacity(ROUND_EXECUTES);
        for _ in 0..ROUND_EXECUTES {
            let measured = multi.execute()?;
            samples.push(measured.gpu_ns);
            last = Some(measured);
        }
        multi_rounds.push(median(&samples));
        let mut total = 0;
        for _ in 0..tokens {
            total += single.execute()?.gpu_ns;
        }
        single_rounds.push(total);
    }
    let last = last.ok_or("no rounds ran")?;
    let (multi_median, single_median) = (median(&multi_rounds), median(&single_rounds));
    Ok(format!(
        "{tokens} {} {} {} {} {} {} {} {}",
        multi_median / 1000,
        cov_permille(&multi_rounds),
        single_median / 1000,
        cov_permille(&single_rounds),
        1000 * multi_median / single_median.max(1),
        last.variant,
        last.form,
        last.allocations,
    ))
}

fn run(options: &Options) -> Result<(), String> {
    let carrier = FloatLayout::from_name(BYTE_CARRIER_NAME)
        .and_then(|layout| NumericFormat::Scalar(layout).to_dtype())
        .ok_or("no byte carrier dtype")?;
    let compute = Numerics::default()
        .activation
        .to_dtype()
        .ok_or("no activation dtype")?;
    let format = NumericFormat::from_name(&options.format).ok_or("unknown format")?;
    let packed_len = format
        .packed_len((options.rows * options.depth) as usize)
        .ok_or("format has no packed length")?;
    let levels: Vec<_> = deterministic_levels(WEIGHT_SEED, (options.rows * options.depth) as usize)
        .into_iter()
        .map(Into::into)
        .collect();
    let mut weight = vec![0; packed_len];
    encode_blocks(&format, &levels, &mut weight).map_err(|error| format!("encode: {error:?}"))?;
    println!(
        "# format={} rows={} k={} rounds={} executes_per_round={ROUND_EXECUTES} driver={} feature_major={}",
        options.format,
        options.rows,
        options.depth,
        options.rounds,
        GpuDriver::for_target().map_or("none", GpuDriver::name),
        options.feature_major
    );
    println!(
        "# R multi_us multi_cov_permille single_sum_us single_cov_permille ratio_permille variant form allocs_per_execute"
    );
    let mut single = make_case(format, &weight, carrier, compute, options, 1)?;
    for &tokens in &options.counts {
        let mut multi = make_case(format, &weight, carrier, compute, options, tokens)?;
        println!(
            "{}",
            measure(&mut multi, &mut single, tokens, options.rounds)?
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let options = match parse_args(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::from(2);
        }
    };
    match run(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
