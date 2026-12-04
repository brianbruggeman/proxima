//! GPU time of one gathered (expert) packed matmul against the sum of R single-token
//! evaluations of it, on synthetic packed expert weights, for the grouped-form minimum of
//! LB-d1 (PROXNUM-775). The driver is the platform's default ([`GpuDriver::for_target`]); no
//! backend is named. The grouped minimum is read against expected tokens per expert, so the
//! arms are keyed by the routed row count R and the expected tokens per expert `ceil(R / E)`.
//!
//! The multi arm is one `[R, k]` activation routed over `E` experts (token `t` to expert
//! `t mod E`, a balanced route, so every expert holds `ceil(R / E)` or one fewer rows). The
//! single arm is R executes of a one-token plan, each with that token's own expert, their per-op
//! GPU times summed (op-timed kernel nanoseconds, weights resident). Which body the multi arm
//! runs is lowering's choice: build once with `OMEGA_GROUPED_GEMM_MIN_TOKENS=1` (the grouped
//! form whenever it is granted) and once with the minimum set above every R (the row-wise
//! gathered body), and read the `form` column.
//!
//! `cargo run -p proxima-omega --release --features instrument --example packed_expert_crossover -- --format <name> [--experts <n>] [--rows <n>] [--k <n>] [--rounds <n>] [--singles-max <n>] <R>...`
//!
//! One line per R: `R expected_per_expert multi_us multi_cov_permille single_sum_us
//! single_cov_permille ratio_permille form`. `single_sum_us` is `n/a` above `--singles-max`.
//! `--experts` is at most 127: the route is built from `i8` values.

use std::collections::BTreeSet;
use std::process::ExitCode;

use omega::backend::{
    Engine, GpuDriver, Plan, execute_plan_named_op_timed, mark_resident, plan_named,
};
use proxima_numeric::encode::encode_blocks;
use proxima_numeric::float_layout::FloatLayout;
use proxima_numeric::format::NumericFormat;
use proxima_numeric::numerics::Numerics;
use proxima_numeric::{DType, NumericPolicy};
use proxima_tensor::map::{self, AxisIndex, AxisTerm};
use proxima_tensor::{
    Extent, IndexMap, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp, append,
};

const DEFAULT_EXPERTS: u32 = 32;
const DEFAULT_ROWS: u32 = 1024;
const DEFAULT_K: u32 = 512;
const DEFAULT_ROUNDS: usize = 5;
const DEFAULT_SINGLES_MAX: u32 = 128;
const MAX_EXPERTS: u32 = 127;
const WARMUP_EXECUTES: usize = 5;
const ROUND_EXECUTES: usize = 21;
const WEIGHT_SEED: u64 = 0x5EED_0001;
const ACTIVATION_SEED: u64 = 0x5EED_0002;
const WEIGHT_NAME: &str = "expert_weight";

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

struct Options {
    format: String,
    experts: u32,
    rows: u32,
    k: u32,
    rounds: usize,
    singles_max: u32,
    counts: Vec<u32>,
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    let mut options = Options {
        format: String::new(),
        experts: DEFAULT_EXPERTS,
        rows: DEFAULT_ROWS,
        k: DEFAULT_K,
        rounds: DEFAULT_ROUNDS,
        singles_max: DEFAULT_SINGLES_MAX,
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
            "--experts" => options.experts = count("--experts")?.min(MAX_EXPERTS),
            "--rows" => options.rows = count("--rows")?,
            "--k" => options.k = count("--k")?,
            "--rounds" => options.rounds = count("--rounds")? as usize,
            "--singles-max" => options.singles_max = count("--singles-max")?,
            "--format" => options.format = args.next().ok_or("--format needs a name")?,
            flag if flag.starts_with("--") => return Err(format!("unknown flag {flag}")),
            tokens => options.counts.push(
                tokens
                    .parse()
                    .map_err(|_| format!("{tokens} is not a row count"))?,
            ),
        }
    }
    if options.format.is_empty() || options.counts.is_empty() {
        return Err("usage: packed_expert_crossover --format <name> [--experts <n>] [--rows <n>] [--k <n>] [--rounds <n>] [--singles-max <n>] <R>...".into());
    }
    Ok(options)
}

fn index_axis(position: u16) -> AxisIndex {
    AxisIndex {
        terms: core::iter::once(AxisTerm::projection(position)).collect(),
        offset: 0,
        len: None,
    }
}

fn build_program(
    carrier: DType,
    compute: DType,
    index: DType,
    options: &Options,
    tokens: u32,
) -> (Vec<Op>, NodeId) {
    let mut program = Vec::new();
    let mut input = |dtype, extents: &[u32], name: &str| {
        append(
            &mut program,
            Op::Input {
                dtype,
                shape: extents
                    .iter()
                    .map(|&extent| Extent::Static(extent))
                    .collect(),
                name: Some(name.into()),
            },
        )
    };
    let weight = input(
        carrier,
        &[options.experts, options.rows, options.k],
        WEIGHT_NAME,
    );
    let route = input(index, &[tokens], "route");
    let activation = input(compute, &[tokens, options.k], "activation");
    let gather = IndexMap::Computed {
        indices: route,
        index_map: map::projection(3, &[0]),
        base: map::IndexPattern {
            iter_rank: 3,
            axes: vec![AxisIndex::default(), index_axis(1), index_axis(2)],
        },
        gathered_dim: 0,
    };
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: compute,
            body: ScalarOp::Multiply,
            operands: vec![
                (weight, gather),
                (activation, IndexMap::Affine(map::projection(3, &[0, 2]))),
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
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: Some("expert_contraction".into()),
        }),
    );
    (program, sum)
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
    fn execute(&mut self, route: &[Element]) -> Result<(u64, String), String> {
        let named = [
            (
                WEIGHT_NAME,
                QuantizedBlock::Packed {
                    codec: self.format,
                    bytes: self.weight,
                },
            ),
            ("route", QuantizedBlock::from(route)),
            ("activation", QuantizedBlock::from(&self.activation[..])),
        ];
        let (_, timings) = execute_plan_named_op_timed(&mut self.plan, &named, None)
            .map_err(|error| error.to_string())?;
        let contraction = timings
            .iter()
            .find(|timing| timing.packed_codec.is_some())
            .ok_or("no op carried the packed codec")?;
        Ok((
            timings.iter().map(|timing| timing.gpu_ns).sum(),
            format!("{:?}", contraction.contraction_form),
        ))
    }
}

fn make_case<'a, Element: From<i8>>(
    format: NumericFormat,
    weight: &'a [u8],
    dtypes: (DType, DType, DType),
    options: &Options,
    tokens: u32,
    route: &[Element],
) -> Result<Case<'a, Element>, String>
where
    for<'any> QuantizedBlock<'any>: From<&'any [Element]>,
{
    let activation: Vec<Element> =
        deterministic_levels(ACTIVATION_SEED, (tokens * options.k) as usize)
            .into_iter()
            .map(Into::into)
            .collect();
    let (program, root) = build_program(dtypes.0, dtypes.1, dtypes.2, options, tokens);
    let named = [
        (
            WEIGHT_NAME,
            QuantizedBlock::Packed {
                codec: format,
                bytes: weight,
            },
        ),
        ("route", QuantizedBlock::from(route)),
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

fn measure<Element>(
    multi: &mut Case<'_, Element>,
    mut single: Option<&mut Case<'_, Element>>,
    routes: &[Element],
    options: &Options,
) -> Result<String, String>
where
    for<'any> QuantizedBlock<'any>: From<&'any [Element]>,
{
    for _ in 0..WARMUP_EXECUTES {
        multi.execute(routes)?;
        if let Some(single) = single.as_deref_mut() {
            single.execute(&routes[..1])?;
        }
    }
    let (mut multi_rounds, mut single_rounds) = (Vec::new(), Vec::new());
    let mut form = String::new();
    for _ in 0..options.rounds {
        let mut samples = Vec::with_capacity(ROUND_EXECUTES);
        for _ in 0..ROUND_EXECUTES {
            let (gpu_ns, measured_form) = multi.execute(routes)?;
            samples.push(gpu_ns);
            form = measured_form;
        }
        multi_rounds.push(median(&samples));
        if let Some(single) = single.as_deref_mut() {
            let mut total = 0;
            for token in 0..routes.len() {
                total += single.execute(&routes[token..=token])?.0;
            }
            single_rounds.push(total);
        }
    }
    let tokens = routes.len() as u32;
    let per_expert = tokens.div_ceil(options.experts);
    let (multi_median, multi_cov) = (median(&multi_rounds), cov_permille(&multi_rounds));
    let singles = if single_rounds.is_empty() {
        String::from("n/a n/a n/a")
    } else {
        let single_median = median(&single_rounds);
        format!(
            "{} {} {}",
            single_median / 1000,
            cov_permille(&single_rounds),
            1000 * multi_median / single_median.max(1)
        )
    };
    Ok(format!(
        "{tokens} {per_expert} {} {multi_cov} {singles} {form}",
        multi_median / 1000
    ))
}

fn run(options: &Options) -> Result<(), String> {
    let carrier = FloatLayout::from_name("uint8")
        .and_then(|layout| NumericFormat::Scalar(layout).to_dtype())
        .ok_or("no byte carrier dtype")?;
    let index = FloatLayout::from_name("int32")
        .and_then(|layout| NumericFormat::Scalar(layout).to_dtype())
        .ok_or("no index dtype")?;
    let compute = Numerics::default()
        .activation
        .to_dtype()
        .ok_or("no activation dtype")?;
    let format = NumericFormat::from_name(&options.format).ok_or("unknown format")?;
    let elements = (options.experts * options.rows * options.k) as usize;
    let packed_len = format
        .packed_len(elements)
        .ok_or("format has no packed length")?;
    let levels: Vec<_> = deterministic_levels(WEIGHT_SEED, elements)
        .into_iter()
        .map(Into::into)
        .collect();
    let mut weight = vec![0; packed_len];
    encode_blocks(&format, &levels, &mut weight).map_err(|error| format!("encode: {error:?}"))?;
    println!(
        "# format={} experts={} rows={} k={} rounds={} executes_per_round={ROUND_EXECUTES} driver={} route=balanced",
        options.format,
        options.experts,
        options.rows,
        options.k,
        options.rounds,
        GpuDriver::for_target().map_or("none", GpuDriver::name)
    );
    println!(
        "# R expected_per_expert multi_us multi_cov_permille single_sum_us single_cov_permille ratio_permille form"
    );
    let dtypes = (carrier, compute, index);
    let mut single = make_case(format, &weight, dtypes, options, 1, &[0_i8.into()])?;
    for &tokens in &options.counts {
        let expert_of =
            |token: u32| i8::try_from(token % options.experts).map_err(|error| error.to_string());
        let routes = (0..tokens)
            .map(|token| expert_of(token).map(Into::into))
            .collect::<Result<Vec<_>, _>>()?;
        let mut multi = make_case(format, &weight, dtypes, options, tokens, &routes)?;
        let singles = (tokens <= options.singles_max).then_some(&mut single);
        println!("{}", measure(&mut multi, singles, &routes, options)?);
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
