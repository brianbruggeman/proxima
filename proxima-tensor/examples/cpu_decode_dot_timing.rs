#![allow(clippy::expect_used)]
//! Wall time of the CPU evaluator's weight x activation dot for every `NumericFormat::ALL`
//! format over a 4 x 4096 weight (`specs/cpu_decode_dot_timing.toml`). `cpu` runs the default
//! grant through `evaluate_quantized`; `cpu_exact` runs the same grant without the
//! activation-quantized dot through `evaluate_quantized_exact`. Those are the two public entries
//! that choose an `Executes`; neither takes `Executes::BASE`, so the fully declined path is not
//! timed here. Weight bytes are llama.cpp fixture blocks tiled to size, else the format's own
//! encoder over the values of the first fixture the manifest lists. Prints
//! `name executes min_ns median_ns` after 50 warm-up and 400 timed runs.
//!
//! `cargo run --release -p proxima-tensor --features config --example cpu_decode_dot_timing`

use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use proxima_numeric::decode_plan::{LaneOps, decode_payload};
use proxima_numeric::{DecodePlan, NumericFormat, decode_blocks, encode_blocks};
use proxima_tensor::cpu::{
    QuantizedBlock, evaluate_quantized, evaluate_quantized_exact, fused_decode_rows,
};
use proxima_tensor::spec::ProgramSpec;
use proxima_tensor::{NodeId, Op};

const TOKENS: usize = 3;
const FEATURES: usize = 4;
const REDUCTION: usize = 4096;
const FIXTURE_ELEMENTS: usize = 1024;
const WARMUP: usize = 50;
const TIMED: usize = 400;
const SPLIT_RUNS: usize = 100;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../proxima-numeric/tests/fixtures/llama_dequant")
}

fn manifest_names() -> Vec<String> {
    let manifest = fs::read_to_string(fixture_dir().join("manifest.tsv")).expect("manifest ships with proxima-numeric");
    manifest
        .lines()
        .skip(1)
        .filter_map(|line| line.split('\t').next())
        .map(str::to_owned)
        .collect()
}

fn fixture_bytes(name: &str) -> Vec<u8> {
    fs::read(fixture_dir().join(format!("{name}.bin"))).expect("fixture named by the manifest exists")
}

fn summarize(mut nanos: Vec<u128>) -> (u128, u128) {
    nanos.sort_unstable();
    (nanos[0], nanos[nanos.len() / 2])
}

fn main() {
    let text = fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("specs/cpu_decode_dot_timing.toml"))
        .expect("spec file is readable");
    let spec: ProgramSpec = toml::from_str(&text).expect("spec parses");
    let program = Vec::<Op>::try_from(&spec).expect("spec lowers to a program");
    let output = NodeId(u32::try_from(program.len() - 1).expect("program fits u32"));

    let names = manifest_names();
    let first = names.first().expect("manifest lists a fixture");
    let first_format = NumericFormat::from_name(&first.to_ascii_lowercase()).expect("manifest names a format");
    let mut values = vec![0.0; FIXTURE_ELEMENTS];
    decode_blocks(&first_format, &fixture_bytes(first), &mut values).expect("fixture decodes");

    let tiles = FEATURES * REDUCTION / FIXTURE_ELEMENTS;
    let weight_bytes = |format: NumericFormat| -> Vec<u8> {
        let listed = names
            .iter()
            .find(|name| NumericFormat::from_name(&name.to_ascii_lowercase()) == Some(format));
        if let Some(name) = listed {
            return fixture_bytes(name).repeat(tiles);
        }
        let length = format.packed_len(FIXTURE_ELEMENTS).expect("fixture elements are whole blocks");
        let mut bytes = vec![0_u8; length];
        encode_blocks(&format, &values, &mut bytes).unwrap_or_else(|error| panic!("{format:?} encode: {error:?}"));
        bytes.repeat(tiles)
    };

    let activation: Vec<_> = values.iter().cycle().take(TOKENS * REDUCTION).copied().collect();
    let arguments: Vec<String> = std::env::args().collect();
    let option = |flag: &str| {
        arguments
            .iter()
            .position(|argument| argument == flag)
            .and_then(|at| arguments.get(at + 1))
    };
    if let Some(only) = option("--only") {
        // profiling mode: loop one format's weight decode (the kernel's own decode) for N seconds
        let seconds: u64 = option("--seconds").and_then(|text| text.parse().ok()).unwrap_or(10);
        let format = NumericFormat::from_name(only).expect("--only names a format");
        let weights = weight_bytes(format);
        let plan = DecodePlan::new(&format, |_| true).expect("every format plans");
        let ops = LaneOps {
            decode: proxima_numeric::float_layout_codec::decode,
            from_int: |value: i32| value as _,
            mul_add: proxima_numeric::fused::mul_add,
            min_term: proxima_numeric::fused::min_term,
            scaled_sub: proxima_numeric::fused::scaled_sub,
        };
        let mut decoded = vec![0.0; FEATURES * REDUCTION];
        let deadline = Instant::now() + std::time::Duration::from_secs(seconds);
        let mut passes = 0u64;
        while Instant::now() < deadline {
            decode_payload(&plan, &weights, &mut decoded, &ops).expect("weight decodes");
            black_box(&decoded);
            passes += 1;
        }
        println!("{only} decode passes={passes}");
        return;
    }
    if let Some(only) = option("--profile") {
        let seconds: u64 = option("--seconds").and_then(|text| text.parse().ok()).unwrap_or(10);
        let format = NumericFormat::from_name(only).expect("--profile names a format");
        let weights = weight_bytes(format);
        let blocks = [
            QuantizedBlock::Packed { codec: format, bytes: &weights },
            activation.as_slice().into(),
        ];
        let deadline = Instant::now() + std::time::Duration::from_secs(seconds);
        let mut passes = 0u64;
        while Instant::now() < deadline {
            black_box(evaluate_quantized_exact(&program, &[], &blocks, &[output]).expect("cpu_exact run"));
            passes += 1;
        }
        println!("{only} exact passes={passes}");
        return;
    }
    let format_filter = option("--format").cloned();
    for format in NumericFormat::ALL {
        if format_filter.as_deref().is_some_and(|only| format.name() != Some(only)) {
            continue;
        }
        let weights = weight_bytes(format);
        let blocks = [
            QuantizedBlock::Packed { codec: format, bytes: &weights },
            activation.as_slice().into(),
        ];
        let name = format.name().unwrap_or("unnamed");
        let mut cpu = Vec::with_capacity(TIMED);
        let mut cpu_exact = Vec::with_capacity(TIMED);
        for run in 0..WARMUP + TIMED {
            let started = Instant::now();
            let granted = evaluate_quantized(&program, &[], &blocks, &[output]).expect("cpu run");
            let granted_nanos = started.elapsed().as_nanos();
            black_box(granted);
            let started = Instant::now();
            let exact = evaluate_quantized_exact(&program, &[], &blocks, &[output]).expect("cpu_exact run");
            let exact_nanos = started.elapsed().as_nanos();
            black_box(exact);
            if run >= WARMUP {
                cpu.push(granted_nanos);
                cpu_exact.push(exact_nanos);
            }
        }
        for (executes, nanos) in [("cpu", cpu), ("cpu_exact", cpu_exact)] {
            let (min, median) = summarize(nanos);
            println!("{name} {executes} {min} {median}");
        }
        // the pieces one eval is made of, each timed with its own `Instant` pair: building the
        // plan, decoding the whole weight once (the kernel's own decode for the format), and the
        // whole fused call over every position (decode plus fold; the fold is rows - decode)
        let ops = LaneOps {
            decode: proxima_numeric::float_layout_codec::decode,
            from_int: |value: i32| value as _,
            mul_add: proxima_numeric::fused::mul_add,
            min_term: proxima_numeric::fused::min_term,
            scaled_sub: proxima_numeric::fused::scaled_sub,
        };
        let plan = DecodePlan::new(&format, |_| true).expect("every format plans");
        let mut decoded = vec![0.0; FEATURES * REDUCTION];
        let (mut plan_ns, mut decode_ns, mut rows_ns) = (u128::MAX, u128::MAX, u128::MAX);
        // the per-row executor build (table included) and its size, to price a per-row build
        let mut executor_ns = u128::MAX;
        let mut executor_bytes = 0;
        for run in 0..WARMUP + SPLIT_RUNS {
            let started = Instant::now();
            let built = plan.executor(&ops);
            let built_ns = started.elapsed().as_nanos();
            executor_bytes = core::mem::size_of_val(&built);
            black_box(&built);
            if run >= WARMUP {
                executor_ns = executor_ns.min(built_ns);
            }
            let started = Instant::now();
            black_box(DecodePlan::new(&format, |_| true).expect("every format plans"));
            let planned = started.elapsed().as_nanos();
            let started = Instant::now();
            if matches!(format, NumericFormat::Scalar(_)) {
                decode_blocks(&format, &weights, &mut decoded).expect("weight decodes");
            } else {
                decode_payload(&plan, &weights, &mut decoded, &ops).expect("weight decodes");
            }
            let decoded_ns = started.elapsed().as_nanos();
            black_box(&decoded);
            let started = Instant::now();
            black_box(fused_decode_rows(&plan, &weights, FEATURES, &activation, TOKENS).expect("fused rows"));
            let fused_ns = started.elapsed().as_nanos();
            if run >= WARMUP {
                plan_ns = plan_ns.min(planned);
                decode_ns = decode_ns.min(decoded_ns);
                rows_ns = rows_ns.min(fused_ns);
            }
        }
        let strided = plan.strided_codes();
        println!(
            "{name} split plan_ns={plan_ns} decode_ns={decode_ns} rows_ns={rows_ns} strided={strided} executor_ns={executor_ns} executor_bytes={executor_bytes}"
        );
    }
}
