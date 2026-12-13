//! Runs the ONNX backend node tests through omega's planner and executor:
//!
//! ```sh
//! cargo run -p proxima-omega --features cpu --example onnx_conformance_omega -- --backend cpu <node-dir>
//! ```
//!
//! The suite, the lowering and the comparison are `proxima-onnx`'s
//! `tests/support/conformance.rs`, the same file the CPU reference example
//! runs; only the evaluator differs. Each graph is planned with
//! `plan_named_exact` and run with `execute_plan_named` under the bit-exact
//! policy. A program the planner declines is an error at the plan stage
//! (`refused: <error>`), never a fallback to another engine. A backend that is
//! not compiled in aborts the run.

use std::env;
use std::path::PathBuf;
use std::process::{self, ExitCode};

use omega::backend::{
    BackendError, Engine, GpuDriver, execute_plan_named, execute_plan_named_typed, plan_named_exact,
};
use proxima_numeric::NumericPolicy;
use proxima_tensor::cpu::{Evaluated, TypedBuffer};
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{NodeId, Op, QuantizedBlock};

#[path = "../../proxima-onnx/tests/support/conformance.rs"]
mod conformance;

use conformance::evaluator::{DEVICE_WITHOUT_TYPED_INPUT, EvaluateFailure, word_feeds};
use conformance::{report, run_suite_with};

#[derive(Clone, Copy)]
struct Target {
    engine: Engine,
    driver: Option<GpuDriver>,
}

fn parse_target(name: &str) -> Result<Target, String> {
    match name {
        "cpu" => Ok(Target {
            engine: Engine::Cpu,
            driver: None,
        }),
        "metal" => Ok(Target {
            engine: Engine::Gpu,
            driver: Some(GpuDriver::Metal),
        }),
        #[cfg(feature = "cuda-driver")]
        "cuda" => Ok(Target {
            engine: Engine::Gpu,
            driver: Some(GpuDriver::Cuda),
        }),
        other => Err(format!(
            "unknown backend `{other}`; this build knows cpu, metal and, with the cuda-driver feature, cuda"
        )),
    }
}

fn environment_failure(source: &BackendError) -> bool {
    matches!(
        source,
        BackendError::NotCompiled { .. } | BackendError::NoGpuDriver
    )
}

fn refuse(source: &BackendError) -> EvaluateFailure {
    if environment_failure(source) {
        eprintln!("aborting: {source}");
        process::exit(2);
    }
    EvaluateFailure::Refused(source.to_string())
}

fn evaluate_through_omega(
    target: Target,
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, &[ConstantLiteral])],
    fed: (&[(&str, &TypedBuffer)], &[NodeId]),
) -> Result<Evaluated, EvaluateFailure> {
    match target.engine {
        Engine::Cpu => evaluate_on_cpu(program, symbols, named, fed),
        _ => evaluate_on_device(target, program, symbols, named, fed),
    }
}

fn evaluate_on_cpu(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, &[ConstantLiteral])],
    (exact, outputs): (&[(&str, &TypedBuffer)], &[NodeId]),
) -> Result<Evaluated, EvaluateFailure> {
    let typed_words = exact
        .iter()
        .map(|(name, buffer)| {
            let words = buffer.to_words().ok_or_else(|| {
                EvaluateFailure::Refused(format!(
                    "input {name} has no word view for the planner to read"
                ))
            })?;
            Ok(((*name).to_owned(), words))
        })
        .collect::<Result<Vec<_>, EvaluateFailure>>()?;
    let word_blocks = named
        .iter()
        .map(|(name, words)| (*name, QuantizedBlock::from(*words)))
        .collect::<Vec<_>>();
    let planning = word_blocks
        .iter()
        .copied()
        .chain(
            typed_words
                .iter()
                .map(|(name, words)| (name.as_str(), QuantizedBlock::from(words.as_slice()))),
        )
        .collect::<Vec<_>>();
    let mut plan = plan_named_exact(
        Engine::Cpu,
        None,
        program,
        symbols,
        &planning,
        outputs,
        NumericPolicy::bit_exact(),
    )
    .map_err(|source| refuse(&source))?;
    execute_plan_named_typed(&mut plan, &word_blocks, exact)
        .map_err(|source| EvaluateFailure::Failed(source.to_string()))
}

fn evaluate_on_device(
    target: Target,
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, &[ConstantLiteral])],
    (exact, outputs): (&[(&str, &TypedBuffer)], &[NodeId]),
) -> Result<Evaluated, EvaluateFailure> {
    let feeds = word_feeds(named, exact, DEVICE_WITHOUT_TYPED_INPUT)?;
    let blocks = feeds
        .iter()
        .map(|(name, words)| (name.as_str(), QuantizedBlock::from(words.as_slice())))
        .collect::<Vec<_>>();
    let mut plan = plan_named_exact(
        target.engine,
        target.driver,
        program,
        symbols,
        &blocks,
        outputs,
        NumericPolicy::bit_exact(),
    )
    .map_err(|source| refuse(&source))?;
    execute_plan_named(&mut plan, &blocks)
        .map_err(|source| EvaluateFailure::Failed(source.to_string()))
}

fn arguments() -> Result<(PathBuf, Target), String> {
    let mut root = None;
    let mut backend = None;
    let mut args = env::args().skip(1);
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--backend" => backend = args.next(),
            _ => root = Some(PathBuf::from(argument)),
        }
    }
    match (root, backend) {
        (Some(root), Some(name)) => Ok((root, parse_target(&name)?)),
        _ => Err("usage: onnx_conformance_omega --backend <cpu|metal|cuda> <node-dir>".to_owned()),
    }
}

fn main() -> ExitCode {
    let (root, target) = match arguments() {
        Ok(parsed) => parsed,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::from(2);
        }
    };
    let evaluator = |program: &[Op],
                     symbols: &[u64],
                     named: &[(&str, &[ConstantLiteral])],
                     fed: (&[(&str, &TypedBuffer)], &[NodeId])|
     -> Result<Evaluated, EvaluateFailure> {
        evaluate_through_omega(target, program, symbols, named, fed)
    };
    let results = match run_suite_with(&root, &evaluator) {
        Ok(results) => results,
        Err(source) => {
            eprintln!("cannot read {}: {source}", root.display());
            return ExitCode::from(2);
        }
    };
    report(&results);
    if results.is_empty() {
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
