#![cfg(all(feature = "std", feature = "cpu"))]
// a failed expect in this test is the cell's own failure report
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "door_support/mod.rs"]
mod mlp;
#[path = "support/shared_path.rs"]
mod shared_path;
mod support;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Display;
use std::fs::File;
use std::future::Future;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::task::{Context, Poll, Waker};

use omega::backend::{
    BackendError, CandidateMeasurement, Engine, GpuDriver, Plan, execute_plan_named,
    execute_plan_named_with_expert_sources, plan_named, plan_named_with_config,
};
#[cfg(all(feature = "metal", target_os = "macos"))]
use omega::backend::{Submission, plan_named_submitted};
use omega::capability::Outcome;
use omega::config::{RuntimeConfig, SelectionConfig, SelectionMode};
use omega::render::Refusal;
#[cfg(feature = "train")]
use omega::train::{
    AdamConfig, TrainConfig, TrainingStep, adam_first_moment_name, adam_second_moment_name,
    build_optimizer_step,
};
#[cfg(feature = "train")]
use proxima_autograd::activation::relu;
#[cfg(feature = "train")]
use proxima_autograd::loss::softmax_cross_entropy;
#[cfg(feature = "train")]
use proxima_numeric::DType;
use proxima_numeric::NumericPolicy;
#[cfg(all(feature = "coreml-lane", target_os = "macos"))]
use proxima_onnx::lower::lower_graph;
#[cfg(all(feature = "coreml-lane", target_os = "macos"))]
use proxima_onnx::pipe::parse_complete;
#[cfg(any(feature = "train", feature = "cuda-driver"))]
use proxima_tensor::ReduceInit;
#[cfg(all(feature = "metal", feature = "instrument", target_os = "macos"))]
use proxima_tensor::bind;
#[cfg(any(
    all(feature = "metal", feature = "instrument", target_os = "macos"),
    all(feature = "coreml-lane", target_os = "macos")
))]
use proxima_tensor::infer;
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::spec::input_leaf;
#[cfg(any(feature = "train", feature = "cuda-driver"))]
use proxima_tensor::spec::{elementwise, reduce};
use proxima_tensor::test_support::Lcg;
use proxima_tensor::{
    Evaluated, Extent, IndexMap, NodeId, Op, QuantizedBlock, ScalarOp, append, projection,
};
use sha2::{Digest, Sha256};

macro_rules! gated_cell {
    (metal $name:ident, $cell:ident, $reason:expr) => {
        gated_cell!(@arg $name, all(feature = "metal", target_os = "macos"), $cell, $reason);
    };
    (cuda $name:ident, $cell:ident, $reason:expr) => {
        gated_cell!(@arg $name, feature = "cuda-driver", $cell, $reason);
    };
    (instrument $name:ident, $cell:ident, $reason:expr) => {
        gated_cell!(@arg $name, feature = "instrument", $cell, $reason);
    };
    (train $name:ident, $cell:ident, $reason:expr) => {
        gated_cell!(@arg $name, feature = "train", $cell, $reason);
    };
    (coreml $name:ident, $cell:ident, $reason:expr) => {
        gated_cell!(@none $name, all(feature = "coreml-lane", target_os = "macos"), $cell, $reason);
    };
    (mlx $name:ident, $cell:ident, $reason:expr) => {
        gated_cell!(@none $name, proxima_mlx, $cell, $reason);
    };
    (replay $name:ident, $cell:ident, $reason:expr) => {
        gated_cell!(@none $name, all(feature = "metal", feature = "instrument", target_os = "macos"), $cell, $reason);
    };
    (@arg $name:ident, $gate:meta, $cell:ident, $reason:expr) => {
        #[cfg($gate)]
        fn $name(label: &str) -> Result<Vec<String>, Outcome> {
            $cell(label)
        }

        #[cfg(not($gate))]
        fn $name(label: &str) -> Result<Vec<String>, Outcome> {
            let _ = label;
            Err(refused($reason))
        }
    };
    (@none $name:ident, $gate:meta, $cell:ident, $reason:expr) => {
        #[cfg($gate)]
        fn $name(label: &str) -> Result<Vec<String>, Outcome> {
            let _ = label;
            $cell()
        }

        #[cfg(not($gate))]
        fn $name(label: &str) -> Result<Vec<String>, Outcome> {
            let _ = label;
            Err(refused($reason))
        }
    };
}

struct Cell {
    outcome: Outcome,
    lines: Vec<String>,
}

#[derive(Default)]
struct Tally {
    row_counts: [usize; 24],
    cpu: usize,
    metal: usize,
    cuda: usize,
    wgpu: usize,
    coreml: usize,
    mlx: usize,
    hip_listed: usize,
    nodevice: usize,
    passed: usize,
    failed: usize,
}

impl Tally {
    fn add_passed(&mut self, row: &str, label: &str) {
        let index = row
            .strip_prefix('C')
            .and_then(|digits| digits.parse::<usize>().ok())
            .unwrap_or(1)
            .saturating_sub(1)
            .min(23);
        self.row_counts[index] += 1;
        self.passed += 1;
        match label {
            "cpu" => self.cpu += 1,
            "metal" => self.metal += 1,
            "cuda" => self.cuda += 1,
            "wgpu" => self.wgpu += 1,
            "coreml" => self.coreml += 1,
            "mlx" => self.mlx += 1,
            _ => {}
        }
    }
}

fn outcome_cell(outcome: Outcome) -> Cell {
    Cell {
        outcome,
        lines: Vec::new(),
    }
}

fn run(row: &str, label: &str) -> Cell {
    let result = match row {
        "C1" => c1_plan_run(label),
        "C2" => c2_candidate_report(label),
        "C3" => c3_dispatch_control(label),
        "C4" => c4_placed_buffers(label),
        "C5" => c5_carried_state(label),
        "C6" => c6_refit(label),
        "C7" => c7_kv_padding(label),
        "C8" => c8_expert_sources(label),
        "C9" => c9_checkpoint_residency(label),
        "C10" => c10_variant_selection(label),
        "C11" => c11_kernel_emit(label),
        "C12" => c12_emit_diagnostics(label),
        "C13" => c13_device_open_probe(label),
        "C14" => c14_device_owner(label),
        "C15" => c15_numeric_config(label),
        "C16" => c16_timing(label),
        "C17" => c17_alloc_counts(label),
        "C18" => c18_kernel_cache(label),
        "C19" => c19_errors(label),
        "C20" => c20_training_step(label),
        "C21" => c21_coreml(label),
        "C22" => c22_mlx(label),
        "C23" => c23_plan_introspection(label),
        "C24" => c24_dispatch_replay(label),
        _ => Err(refused("unknown capability row")),
    };
    match result {
        Ok(lines) => Cell {
            outcome: Outcome::Passed,
            lines,
        },
        Err(outcome) => outcome_cell(outcome),
    }
}

fn refused(reason: &'static str) -> Outcome {
    Outcome::Refused(Refusal::Malformed(reason))
}

fn outcome_from_message(message: &str) -> Outcome {
    let lowered = message.to_lowercase();
    let missing = [
        "no device",
        "nodevice",
        "no adapter",
        "no compiled driver",
        "no gpu driver",
        "no metal",
        "no cuda",
        "mtlcreatesystemdefaultdevice",
    ]
    .iter()
    .any(|needle| lowered.contains(needle));
    if missing {
        Outcome::NoDevice
    } else {
        eprintln!("cell refused: {message}");
        refused("backend refused plan or execute")
    }
}

fn from_backend(error: BackendError) -> Outcome {
    outcome_from_message(&error.to_string())
}

fn from_display(error: impl Display) -> Outcome {
    outcome_from_message(&error.to_string())
}

fn driver_for(label: &str) -> Option<GpuDriver> {
    match label {
        "metal" => Some(GpuDriver::Metal),
        "wgpu" => Some(GpuDriver::Wgpu),
        #[cfg(feature = "cuda-driver")]
        "cuda" => Some(GpuDriver::Cuda),
        _ => None,
    }
}

fn target_for(label: &str) -> (Engine, Option<GpuDriver>) {
    if label == "cpu" {
        (Engine::Cpu, None)
    } else {
        (Engine::Gpu, driver_for(label))
    }
}

fn elementwise_fixture() -> support::RealForwardFixture {
    let element = proxima_numeric::NumericFormat::default()
        .to_dtype()
        .expect("the default format names a dtype");
    let mut program = Vec::new();
    let left = input_leaf(&mut program, element, vec![Extent::Static(8)], "left");
    let right = input_leaf(&mut program, element, vec![Extent::Static(8)], "right");
    let output = append(
        &mut program,
        Op::Elementwise {
            dtype: element,
            body: ScalarOp::Add,
            operands: vec![
                (left, IndexMap::Affine(projection(1, &[0]))),
                (right, IndexMap::Affine(projection(1, &[0]))),
            ],
            name: None,
        },
    );
    let mut rng = Lcg(11);
    let left_values: Vec<_> = (0..8).map(|_| rng.next_unit()).collect();
    let right_values: Vec<_> = (0..8).map(|_| rng.next_unit()).collect();
    (
        program,
        Vec::new(),
        vec![output],
        vec![
            ("left".to_owned(), left_values),
            ("right".to_owned(), right_values),
        ],
    )
}

fn with_elementwise_cell<R>(
    run_cell: impl for<'a> FnOnce(
        &'a [Op],
        &'a [u64],
        &'a [NodeId],
        Vec<(&'a str, QuantizedBlock<'a>)>,
    ) -> R,
) -> R {
    let (program, symbols, roots, owned) = elementwise_fixture();
    let named = support::as_named_blocks(&owned);
    run_cell(&program, &symbols, &roots, named)
}

const TOLERANCE: ConstantLiteral = 1e-3;

fn within_tolerance(left: &[ConstantLiteral], right: &[ConstantLiteral]) -> bool {
    let mut matching = left.iter().zip(right);
    left.len() == right.len() && matching.all(|(got, want)| (got - want).abs() < TOLERANCE)
}

fn agrees(oracle: &Evaluated, actual: &Evaluated) -> bool {
    within_tolerance(oracle.root(), actual.root())
}

fn control_differs(oracle: &Evaluated, actual: &Evaluated) -> bool {
    let want = oracle.root();
    let got = actual.root();
    want.len() == got.len()
        && want
            .iter()
            .zip(got.iter())
            .all(|(left, right)| ((left + 0.5) - right).abs() >= TOLERANCE)
}

fn check_agreement(oracle: &Evaluated, actual: &Evaluated) -> Result<(), Outcome> {
    if !agrees(oracle, actual) {
        return Err(refused("device output differs from cpu oracle"));
    }
    if !control_differs(oracle, actual) {
        return Err(refused("altered expected value matched"));
    }
    Ok(())
}

fn target_policy() -> NumericPolicy {
    NumericPolicy::default().with_flash_narrowing(true)
}

fn planned(
    label: &str,
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'_>)],
    roots: &[NodeId],
) -> Result<(Evaluated, Plan), Outcome> {
    let oracle = support::evaluate_gpu_oracle(program, symbols, named, roots);
    let (engine, driver) = target_for(label);
    let plan = plan_named(
        engine,
        driver,
        program,
        symbols,
        named,
        roots,
        target_policy(),
    )
    .map_err(from_backend)?;
    Ok((oracle, plan))
}

fn plan_and_compare(
    label: &str,
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'_>)],
    roots: &[NodeId],
) -> Result<Evaluated, Outcome> {
    let (oracle, mut plan) = planned(label, program, symbols, named, roots)?;
    let evaluated = execute_plan_named(&mut plan, named).map_err(from_backend)?;
    check_agreement(&oracle, &evaluated)?;
    Ok(evaluated)
}

fn block_on_ready<F>(future: F) -> Result<shared_path::SharedOutput, Outcome>
where
    F: Future<Output = anyhow::Result<shared_path::SharedOutput>>,
{
    let waker = Waker::noop();
    let mut context = Context::from_waker(waker);
    let mut future = core::pin::pin!(future);
    match future.as_mut().poll(&mut context) {
        Poll::Ready(Ok(output)) => Ok(output),
        Poll::Ready(Err(error)) => Err(from_display(error)),
        Poll::Pending => Err(refused("shared path call pending")),
    }
}

fn mlp_output(label: &str) -> Result<shared_path::SharedOutput, Outcome> {
    let target = shared_path::Target {
        engine: if label == "cpu" {
            Engine::Cpu
        } else {
            Engine::Gpu
        },
        gpu_driver: driver_for(label),
    };
    let path = shared_path::SharedPath::from_bytes(mlp::two_layer_mlp_bytes(), target);
    let batch = shared_path::SharedBatch {
        pins: BTreeMap::new(),
        inputs: vec![("x".to_owned(), mlp::MLP_INPUT.to_vec())],
    };
    block_on_ready(path.call(batch))
}

fn cpu_mlp_cell(output: &shared_path::SharedOutput) -> Result<Vec<String>, Outcome> {
    let node = output.node("y").expect("y is a declared graph output");
    let (values, shape) = output.evaluated.get(node).expect("y was evaluated");
    assert_eq!(shape, &[2, 2], "mlp output shape");
    let expected = [0.599_888_4, 0.400_111_6, 0.434_749_25, 0.565_250_74];
    let within = within_tolerance(values, &expected);
    assert!(within, "cpu softmax values {values:?} differ from expected");
    let mut altered = expected;
    altered[0] += 0.1;
    assert!(
        !within_tolerance(values, &altered),
        "altered expected value must differ"
    );
    Ok(Vec::new())
}

fn compare_mlp(expected: &shared_path::SharedOutput, actual: &shared_path::SharedOutput) -> bool {
    let expected_node = expected.node("y").expect("cpu y node");
    let actual_node = actual.node("y").expect("gpu y node");
    let (expected_values, expected_shape) = expected
        .evaluated
        .get(expected_node)
        .expect("cpu y evaluated");
    let (actual_values, actual_shape) = actual.evaluated.get(actual_node).expect("gpu y evaluated");
    expected_shape == actual_shape && within_tolerance(expected_values, actual_values)
}

fn c1_plan_run(label: &str) -> Result<Vec<String>, Outcome> {
    let output = mlp_output(label)?;
    if label == "cpu" {
        return cpu_mlp_cell(&output);
    }
    let cpu_output = mlp_output("cpu")?;
    if compare_mlp(&cpu_output, &output) {
        Ok(Vec::new())
    } else {
        Err(refused("gpu mlp differs from cpu"))
    }
}

fn candidate_config(label: &str) -> RuntimeConfig {
    RuntimeConfig {
        engine: "gpu".to_owned(),
        gpu_driver: label.to_owned(),
        numeric: target_policy(),
        ..RuntimeConfig::default()
    }
}

fn c2_candidate_report(label: &str) -> Result<Vec<String>, Outcome> {
    with_elementwise_cell(|program, symbols, roots, named| {
        let config = candidate_config(label);
        let (mut plan, report) = plan_named_with_config(&config, program, symbols, &named, roots)
            .map_err(from_backend)?;
        if report.is_empty() {
            return Err(refused("candidate report is empty"));
        }
        for record in &report {
            assert!(
                !record.device_identity.is_empty(),
                "candidate measurement must carry a device identity"
            );
        }
        let evaluated = execute_plan_named(&mut plan, &named).map_err(from_backend)?;
        let oracle = support::evaluate_gpu_oracle(program, symbols, &named, roots);
        check_agreement(&oracle, &evaluated)?;
        Ok(Vec::new())
    })
}

gated_cell!(
    metal c3_dispatch_control,
    dispatch_cells,
    "dispatch control needs metal"
);

#[cfg(all(feature = "metal", target_os = "macos"))]
fn dispatch_cells(label: &str) -> Result<Vec<String>, Outcome> {
    with_elementwise_cell(|program, symbols, roots, named| {
        let oracle = support::evaluate_gpu_oracle(program, symbols, &named, roots);
        let (engine, driver) = target_for(label);
        for dispatch in [omega::DispatchType::Serial, omega::DispatchType::Concurrent] {
            let submission = Submission {
                dispatch_type: dispatch,
                ..Submission::default()
            };
            let mut plan = plan_named_submitted(
                engine,
                driver,
                (program, symbols, &named, roots),
                target_policy(),
                submission,
            )
            .map_err(from_backend)?;
            let evaluated = execute_plan_named(&mut plan, &named).map_err(from_backend)?;
            check_agreement(&oracle, &evaluated)?;
        }
        Ok(Vec::new())
    })
}

fn c4_placed_buffers(label: &str) -> Result<Vec<String>, Outcome> {
    with_elementwise_cell(|program, symbols, roots, named| {
        plan_and_compare(label, program, symbols, &named, roots)?;
        placed_round_trip()?;
        Ok(Vec::new())
    })
}

fn placed_round_trip() -> Result<(), Outcome> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        let buffer = omega::allocate_placed_buffer(64).map_err(from_display)?;
        omega::zero_placed_buffer(&buffer, 64).map_err(from_display)?;
        if omega::placed_buffer_len(&buffer) != 64 {
            return Err(refused("placed buffer length differs"));
        }
        let format = proxima_numeric::NumericFormat::default();
        let codec = proxima_numeric::FormatCodec::for_format(&format)
            .ok_or_else(|| refused("default numeric format has no codec"))?;
        let decoded = omega::read_placed_buffer(&buffer, 0, &codec, 16).map_err(from_display)?;
        if decoded.iter().any(|value| *value != 0.0) {
            return Err(refused("zeroed placed buffer is not zero"));
        }
    }
    Ok(())
}

gated_cell!(cuda c5_carried_state, carried_cells, "carried state needs cuda-driver");
#[cfg(feature = "cuda-driver")]
fn carried_program() -> Result<(Vec<Op>, NodeId, NodeId, NodeId), Outcome> {
    let format = proxima_numeric::NumericFormat::default();
    let dtype = format.to_dtype().expect("a dtype");
    let mut program = Vec::new();
    let shape = |rows: Extent| vec![rows, Extent::Static(8)];
    let cache = input_leaf(&mut program, dtype, shape(Extent::Symbolic(0)), "cache");
    let row = input_leaf(&mut program, dtype, shape(Extent::Static(1)), "row");
    let add = ScalarOp::Add;
    let pair = [(row, "ab->ab"); 2];
    let appended = elementwise(&mut program, dtype, add, &pair).map_err(from_display)?;
    let zero = ReduceInit::Zero;
    let total = reduce(&mut program, dtype, add, zero, cache, "ab->ab", "b->ab");
    let column_sum = total.map_err(from_display)?;
    Ok((program, cache, appended, column_sum))
}
#[cfg(feature = "cuda-driver")]
fn carried_row(step: usize) -> Vec<ConstantLiteral> {
    (0..8)
        .map(|column| ((step * 8 + column + 13) % 97) as ConstantLiteral * 0.25)
        .collect()
}
#[cfg(feature = "cuda-driver")]
fn carried_cells(label: &str) -> Result<Vec<String>, Outcome> {
    let (program, cache, appended, column_sum) = carried_program()?;
    let (symbols, roots) = ([8_u64], [appended, column_sum]);
    let mut host_cache = Vec::with_capacity(16);
    host_cache.extend((0..16).map(|index| (index % 97) as ConstantLiteral * 0.25));
    let seed = [host_cache.as_slice(), &[0.0; 48]].concat();
    let mut owned = vec![("cache".to_owned(), seed)];
    owned.push(("row".to_owned(), carried_row(0)));
    let named = support::as_named_blocks(&owned);
    let (_, mut plan) = planned(label, &program, &symbols, &named, &roots)?;
    let pair = (cache, appended, proxima_numeric::NumericFormat::default());
    let carried = omega::backend::carry_cuda_rows(&mut plan, &[pair], 2);
    if !carried {
        return Err(refused("cuda plan refused to carry the appended rows"));
    }
    let context: (&[Op], &[u64], &[NodeId]) = (&program, &symbols, &roots);
    for step in 0..3 {
        carried_step(&mut plan, context, &mut host_cache, step)?;
    }
    omega::backend::accept_cuda_rows(&mut plan, 0).map_err(from_backend)?;
    host_cache.truncate(host_cache.len() - 8);
    drained_rows(&mut plan, cache, &host_cache)?;
    Ok(Vec::new())
}
#[cfg(feature = "cuda-driver")]
fn carried_step(
    plan: &mut Plan,
    context: (&[Op], &[u64], &[NodeId]),
    host_cache: &mut Vec<ConstantLiteral>,
    step: usize,
) -> Result<(), Outcome> {
    let (program, symbols, roots) = context;
    let row = carried_row(step);
    let mut block = host_cache.clone();
    block.resize(64, 0.0);
    let mut blocks = vec![("row".to_owned(), row.clone())];
    blocks.push(("cache".to_owned(), block.clone()));
    let named = support::as_named_blocks(&blocks);
    let oracle = support::evaluate_gpu_oracle(program, symbols, &named, roots);
    let upload = if step == 0 { block } else { Vec::new() };
    let blocks = vec![("cache".to_owned(), upload), ("row".to_owned(), row)];
    let named = support::as_named_blocks(&blocks);
    let evaluated = execute_plan_named(plan, &named).map_err(from_backend)?;
    check_agreement(&oracle, &evaluated)?;
    if evaluated.get(roots[0]).is_some() {
        return Err(refused("appended rows were read back on a carried step"));
    }
    host_cache.extend_from_slice(oracle.get(roots[0]).map_or(&[][..], |(values, _)| values));
    Ok(())
}
#[cfg(feature = "cuda-driver")]
fn drained_rows(plan: &mut Plan, cache: NodeId, host: &[ConstantLiteral]) -> Result<(), Outcome> {
    let drained = omega::backend::drain_cuda_appended_rows(plan).map_err(from_backend)?;
    if drained.len() != 1 || drained[0].0 != cache {
        return Err(refused("drained rows are not keyed by the cache input"));
    }
    if !within_tolerance(&drained[0].1, host) {
        return Err(refused("drained cache rows differ from the host append"));
    }
    let _ = omega::backend::carry_cuda_rows(plan, &[], 0);
    Ok(())
}
fn c6_refit(label: &str) -> Result<Vec<String>, Outcome> {
    let low = support::real_forward_fixture_with_cached_len(3);
    let high = support::real_forward_fixture_with_cached_len(35);
    let (program, low_symbols, roots, owned) = &low;
    let named = support::as_named_blocks(owned);
    let (oracle_low, mut plan) = planned(label, program, low_symbols, &named, roots)?;
    let first = execute_plan_named(&mut plan, &named).map_err(from_backend)?;
    check_agreement(&oracle_low, &first)?;
    let (_, high_symbols, _, high_owned) = &high;
    let refitted = refit_plan(&mut plan, high_symbols)?;
    let high_named = support::as_named_blocks(high_owned);
    if refitted {
        let oracle = support::evaluate_gpu_oracle(program, high_symbols, &high_named, roots);
        let evaluated = execute_plan_named(&mut plan, &high_named).map_err(from_backend)?;
        check_agreement(&oracle, &evaluated)?;
        Ok(Vec::new())
    } else {
        let evaluated = execute_plan_named(&mut plan, &named).map_err(from_backend)?;
        check_agreement(&oracle_low, &evaluated)?;
        Ok(Vec::new())
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn refit_plan(plan: &mut Plan, symbols: &[u64]) -> Result<bool, Outcome> {
    omega::backend::refit_symbols(plan, symbols).map_err(from_display)
}

#[cfg(all(
    not(all(feature = "metal", target_os = "macos")),
    feature = "cuda-driver"
))]
fn refit_plan(plan: &mut Plan, symbols: &[u64]) -> Result<bool, Outcome> {
    omega::backend::refit_cuda_symbols(plan, symbols, target_policy()).map_err(from_backend)
}

#[cfg(not(any(all(feature = "metal", target_os = "macos"), feature = "cuda-driver")))]
fn refit_plan(plan: &mut Plan, symbols: &[u64]) -> Result<bool, Outcome> {
    let _ = (plan, symbols);
    Ok(false)
}

fn c7_kv_padding(label: &str) -> Result<Vec<String>, Outcome> {
    with_elementwise_cell(|program, symbols, roots, named| {
        let (oracle, mut plan) = planned(label, program, symbols, &named, roots)?;
        if omega::backend::plan_pads_kv(&plan, |_| false) {
            return Err(refused("elementwise plan reports padding"));
        }
        omega::backend::probe_pads_kv(
            driver_for(label).ok_or(Outcome::NoDevice)?,
            omega::config::KvPaddingPolicy::Padded,
            program,
            symbols,
            roots,
            target_policy(),
            |_| false,
        )
        .map_err(from_backend)?;
        let evaluated = execute_plan_named(&mut plan, &named).map_err(from_backend)?;
        check_agreement(&oracle, &evaluated)?;
        Ok(Vec::new())
    })
}

fn c8_expert_sources(label: &str) -> Result<Vec<String>, Outcome> {
    with_elementwise_cell(|program, symbols, roots, named| {
        omega::backend::register_expert_mapping(&[]);
        let (oracle, mut plan) = planned(label, program, symbols, &named, roots)?;
        let evaluated = execute_plan_named_with_expert_sources(&mut plan, &named, None);
        omega::backend::clear_expert_source_cache();
        let evaluated = evaluated.map_err(from_backend)?;
        check_agreement(&oracle, &evaluated)?;
        Ok(Vec::new())
    })
}

fn c9_checkpoint_residency(label: &str) -> Result<Vec<String>, Outcome> {
    with_elementwise_cell(|program, symbols, roots, named| {
        let (oracle, mut plan) = planned(label, program, symbols, &named, roots)?;
        let mut resident: BTreeSet<&str> = BTreeSet::new();
        resident.insert("left");
        resident.insert("right");
        omega::backend::mark_resident(&mut plan, &resident);
        let first = execute_plan_named(&mut plan, &named);
        omega::backend::mark_plan_time_constants_resident(&mut plan);
        let second = execute_plan_named(&mut plan, &named);
        omega::backend::release_resident_names(["left", "right"]);
        for evaluated in [first, second] {
            let evaluated = evaluated.map_err(from_backend)?;
            check_agreement(&oracle, &evaluated)?;
        }
        Ok(Vec::new())
    })
}

fn measured_config(label: &str) -> RuntimeConfig {
    let selection = SelectionConfig {
        mode: SelectionMode::MinimumMeasuredWallTime,
        ..SelectionConfig::default()
    };
    RuntimeConfig {
        selection,
        ..candidate_config(label)
    }
}

fn checked_report(report: &[CandidateMeasurement]) -> Result<(), Outcome> {
    if report.is_empty()
        || report
            .iter()
            .any(|record| record.device_identity.is_empty())
    {
        return Err(refused("candidate report missing identity"));
    }
    if !report.iter().any(|record| record.selected) {
        return Err(refused("no candidate was selected"));
    }
    Ok(())
}

fn c10_variant_selection(label: &str) -> Result<Vec<String>, Outcome> {
    with_elementwise_cell(|program, symbols, roots, named| {
        let oracle = support::evaluate_gpu_oracle(program, symbols, &named, roots);
        let config = measured_config(label);
        let (mut plan, report) = plan_named_with_config(&config, program, symbols, &named, roots)
            .map_err(from_backend)?;
        checked_report(&report)?;
        let evaluated = execute_plan_named(&mut plan, &named).map_err(from_backend)?;
        check_agreement(&oracle, &evaluated)?;
        Ok(Vec::new())
    })
}

fn sha256_hex(text: &str) -> String {
    let digest = Sha256::digest(text.as_bytes());
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn plan_identities(plan: &Plan) -> Result<Vec<String>, Outcome> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if let Plan::Metal(handle) = plan {
        return handle.kernel_keys().map_err(from_display);
    }
    #[cfg(feature = "wgpu-backend")]
    if let Plan::Wgpu(handle) = plan {
        return handle.kernel_identities().map_err(from_display);
    }
    #[cfg(feature = "cuda-driver")]
    if let Some(identities) = omega::backend::cuda_kernel_identities(plan) {
        return Ok(identities);
    }
    let _ = plan;
    Err(refused("no kernel identity reader for this plan"))
}

fn c11_kernel_emit(label: &str) -> Result<Vec<String>, Outcome> {
    with_elementwise_cell(|program, symbols, roots, named| {
        let (oracle, mut plan) = planned(label, program, symbols, &named, roots)?;
        let evaluated = execute_plan_named(&mut plan, &named).map_err(from_backend)?;
        check_agreement(&oracle, &evaluated)?;
        let identities = plan_identities(&plan)?;
        if identities.is_empty() {
            return Err(refused("plan produced no kernel identity"));
        }
        let lines = identities
            .iter()
            .map(|identity| format!("identity C11:{label} {}", sha256_hex(identity)))
            .collect();
        Ok(lines)
    })
}

fn c12_emit_diagnostics(label: &str) -> Result<Vec<String>, Outcome> {
    with_elementwise_cell(|program, symbols, roots, named| {
        plan_and_compare(label, program, symbols, &named, roots)?;
        emit_diagnostics(program, symbols, roots)
    })
}

#[cfg(all(feature = "metal", feature = "instrument", target_os = "macos"))]
fn emit_diagnostic_lines(
    program: &[Op],
    symbols: &[u64],
    roots: &[NodeId],
) -> Result<Vec<String>, Outcome> {
    let shapes = infer(program, symbols).map_err(from_display)?;
    let resolved = bind(program, &shapes, roots, target_policy()).map_err(from_display)?;
    let Some(root) = roots.first() else {
        return Err(refused("program names no root"));
    };
    let Some(bound) = resolved.iter().find(|candidate| candidate.node == *root) else {
        return Err(refused("program bound no root op"));
    };
    let codecs = bound.operand_formats().collect::<Vec<_>>();
    if omega::msl::diagnose_tiled_gemm_block(bound, &codecs, &[]).is_ok() {
        return Err(refused("elementwise op diagnosed as tiled gemm"));
    }
    Ok(Vec::new())
}

fn emit_diagnostics(
    program: &[Op],
    symbols: &[u64],
    roots: &[NodeId],
) -> Result<Vec<String>, Outcome> {
    #[cfg(all(feature = "metal", feature = "instrument", target_os = "macos"))]
    {
        emit_diagnostic_lines(program, symbols, roots)
    }
    #[cfg(not(all(feature = "metal", feature = "instrument", target_os = "macos")))]
    {
        let _ = (program, symbols, roots);
        Err(refused("emit diagnostics need metal and instrument"))
    }
}

fn c13_device_open_probe(label: &str) -> Result<Vec<String>, Outcome> {
    match label {
        #[cfg(feature = "cuda-driver")]
        "cuda" => c13_native_open_probe(),
        #[cfg(feature = "wgpu-backend")]
        "wgpu" => c13_portable_plan(),
        _ => Err(refused("no device open probe for label")),
    }
}

#[cfg(feature = "cuda-driver")]
fn c13_native_open_probe() -> Result<Vec<String>, Outcome> {
    let _driver = omega::CudaDriver::new(0).map_err(from_display)?;
    let facts = omega::backend::device_facts(GpuDriver::Cuda, None).map_err(from_backend)?;
    with_elementwise_cell(|program, symbols, roots, named| {
        let bound = omega::cuda_driver::probe_bound_graph(
            program,
            symbols,
            roots,
            &named,
            target_policy(),
            None,
            &facts,
        )
        .map_err(from_display)?;
        if bound.is_empty() {
            return Err(refused("bound graph probe is empty"));
        }
        Ok(Vec::new())
    })
}

#[cfg(feature = "wgpu-backend")]
fn c13_portable_plan() -> Result<Vec<String>, Outcome> {
    with_elementwise_cell(|program, symbols, roots, named| {
        let (oracle, mut plan) = planned("wgpu", program, symbols, &named, roots)?;
        let evaluated = execute_plan_named(&mut plan, &named).map_err(from_backend)?;
        check_agreement(&oracle, &evaluated)?;
        let Plan::Wgpu(handle) = &plan else {
            return Err(refused("portable plan is not a wgpu plan"));
        };
        if handle.device_identity().is_empty() || handle.resolved_op_count() == 0 {
            return Err(refused("portable plan carries no device identity"));
        }
        Ok(Vec::new())
    })
}

fn c14_device_owner(label: &str) -> Result<Vec<String>, Outcome> {
    match label {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        "metal" => owner_context_cells(),
        #[cfg(feature = "cuda-driver")]
        "cuda" => owner_registry_cells(),
        _ => Err(refused("no device owner for label")),
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn owner_context_cells() -> Result<Vec<String>, Outcome> {
    let mut context = omega::metal::MetalContext::new(None, None);
    {
        let mut guard = context.activate();
        guard.clear();
    }
    let mut second = omega::metal::MetalContext::default();
    let guard: omega::metal::MetalContextGuard<'_> = second.activate();
    drop(guard);
    Ok(Vec::new())
}

#[cfg(feature = "cuda-driver")]
fn owner_registry_cells() -> Result<Vec<String>, Outcome> {
    let service = std::sync::Arc::new(());
    let mut registry = omega::device_owner::PlanRegistry::new(std::sync::Arc::clone(&service), 2);
    let lease = registry.register(7_u64).map_err(from_display)?;
    let job = registry.begin_job(&lease).map_err(from_display)?;
    *registry.resolve_job_mut(&job).map_err(from_display)? += 1;
    registry.complete_job(job).map_err(from_display)?;
    registry.retire(&lease).map_err(from_display)?;
    let (sender, receiver) =
        proxima_primitives::sync::mpsc::channel::<omega::device_owner::Command<u32>>(1);
    let handle =
        omega::device_owner::DeviceHandle::<u32>::new(omega::device_owner::DeviceKey(0), sender);
    if handle.key() != omega::device_owner::DeviceKey(0) {
        return Err(refused("device handle key differs"));
    }
    drop(handle);
    let waker = Waker::noop();
    let mut context = Context::from_waker(waker);
    let mut future = core::pin::pin!(omega::device_owner::run_owner(
        receiver,
        (),
        |_, _, _| omega::device_owner::OwnerFlow::Continue,
        |_, _| {}
    ));
    match future.as_mut().poll(&mut context) {
        Poll::Ready(()) => Ok(Vec::new()),
        Poll::Pending => Err(refused("device owner loop did not drain")),
    }
}

fn label_config(label: &str) -> RuntimeConfig {
    if label == "cpu" {
        RuntimeConfig {
            engine: "cpu".to_owned(),
            numeric: target_policy(),
            ..RuntimeConfig::default()
        }
    } else {
        candidate_config(label)
    }
}

fn c15_numeric_config(label: &str) -> Result<Vec<String>, Outcome> {
    with_elementwise_cell(|program, symbols, roots, named| {
        let oracle = support::evaluate_gpu_oracle(program, symbols, &named, roots);
        let config = label_config(label);
        let (mut plan, _report) = plan_named_with_config(&config, program, symbols, &named, roots)
            .map_err(from_backend)?;
        apply_math_mode(label, &mut plan)?;
        let evaluated = execute_plan_named(&mut plan, &named).map_err(from_backend)?;
        check_agreement(&oracle, &evaluated)?;
        Ok(Vec::new())
    })
}

fn apply_math_mode(label: &str, plan: &mut Plan) -> Result<(), Outcome> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if label == "metal" {
        omega::backend::set_math_mode(plan, omega::metal::MathMode::Safe).map_err(from_display)?;
        if let Plan::Metal(handle) = plan
            && handle.math_mode() != omega::metal::MathMode::Safe
        {
            return Err(refused("plan math mode was not applied"));
        }
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    let _ = plan;
    let _ = label;
    Ok(())
}

gated_cell!(instrument c16_timing, timing_cells, "timing needs instrument");

#[cfg(feature = "instrument")]
fn timing_cells(label: &str) -> Result<Vec<String>, Outcome> {
    with_elementwise_cell(|program, symbols, roots, named| {
        let (oracle, mut plan) = planned(label, program, symbols, &named, roots)?;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if label == "metal" {
            let _ = omega::metal::metal_stage_totals();
        }
        let (evaluated, timings) =
            omega::backend::execute_plan_named_op_timed(&mut plan, &named, None)
                .map_err(from_backend)?;
        check_agreement(&oracle, &evaluated)?;
        if timings.is_empty() {
            return Err(refused("timed plan returned no op timing"));
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if label == "metal" {
            let totals = omega::metal::metal_stage_totals();
            if totals.gpu_exec_calls == 0 {
                return Err(refused("timed plan counted no gpu execute"));
            }
        }
        let _ = label;
        Ok(Vec::new())
    })
}

fn c17_alloc_counts(label: &str) -> Result<Vec<String>, Outcome> {
    with_elementwise_cell(|program, symbols, roots, named| {
        let (oracle, mut plan) = planned(label, program, symbols, &named, roots)?;
        let evaluated = execute_plan_named(&mut plan, &named).map_err(from_backend)?;
        check_agreement(&oracle, &evaluated)?;
        let driver = driver_for(label).ok_or(Outcome::NoDevice)?;
        let allocated = driver
            .allocated_device_bytes()
            .ok_or_else(|| refused("driver reports no allocated device bytes"))?;
        let arena = omega::backend::plan_arena_allocated_bytes(&plan);
        if label == "metal" && (allocated == 0 || arena == 0) {
            return Err(refused("metal plan reported no allocated bytes"));
        }
        Ok(Vec::new())
    })
}

#[derive(Default)]
struct CacheSnapshot {
    lowers: u64,
    #[cfg(feature = "wgpu-backend")]
    misses: u64,
    #[cfg(feature = "wgpu-backend")]
    hits: u64,
    #[cfg(feature = "cuda-driver")]
    driver: Option<omega::CudaDriver>,
    #[cfg(feature = "cuda-driver")]
    compilations: u64,
    #[cfg(feature = "cuda-driver")]
    disk_hits: u64,
}

fn c18_kernel_cache(label: &str) -> Result<Vec<String>, Outcome> {
    with_elementwise_cell(|program, symbols, roots, named| {
        let oracle = support::evaluate_gpu_oracle(program, symbols, &named, roots);
        let (engine, driver) = target_for(label);
        let _first = cached_plan(engine, driver, program, symbols, &named, roots, &oracle)?;
        let before = cache_begin(label)?;
        let _second = cached_plan(engine, driver, program, symbols, &named, roots, &oracle)?;
        let (hits, lowers, renders) = cache_finish(label, before);
        Ok(vec![format!(
            "cache-hit C18:{label} hits={hits} lowers={lowers} renders={renders}"
        )])
    })
}

fn cached_plan(
    engine: Engine,
    driver: Option<GpuDriver>,
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'_>)],
    roots: &[NodeId],
    oracle: &Evaluated,
) -> Result<Plan, Outcome> {
    let mut plan = plan_named(
        engine,
        driver,
        program,
        symbols,
        named,
        roots,
        target_policy(),
    )
    .map_err(from_backend)?;
    let evaluated = execute_plan_named(&mut plan, named).map_err(from_backend)?;
    check_agreement(oracle, &evaluated)?;
    Ok(plan)
}

fn cache_begin(label: &str) -> Result<CacheSnapshot, Outcome> {
    // every other field is feature gated, so without those features the base fills nothing
    #[cfg_attr(
        not(any(feature = "wgpu-backend", feature = "cuda-driver")),
        expect(clippy::needless_update)
    )]
    let mut snapshot = CacheSnapshot {
        lowers: omega::bind_plan::BIND_AND_LOWER_CALLS.get(),
        ..CacheSnapshot::default()
    };
    cache_begin_portable(label, &mut snapshot);
    #[cfg(feature = "cuda-driver")]
    if label == "cuda" {
        let driver = omega::backend::shared_cuda_driver().map_err(from_display)?;
        snapshot.compilations = driver.kernel_compilations();
        snapshot.disk_hits = driver.disk_cache_hits();
        snapshot.driver = Some(driver);
    }
    let _ = (label, &snapshot);
    Ok(snapshot)
}

fn cache_begin_portable(label: &str, snapshot: &mut CacheSnapshot) {
    #[cfg(all(feature = "metal", feature = "instrument", target_os = "macos"))]
    if label == "metal" {
        let _ = omega::metal::metal_stage_totals();
    }
    #[cfg(feature = "wgpu-backend")]
    if label == "wgpu" {
        snapshot.misses = omega::wgpu_driver::PIPELINE_MISSES.get();
        snapshot.hits = omega::wgpu_driver::PIPELINE_HITS.get();
    }
    let _ = label;
    let _ = snapshot;
}

fn cache_finish(label: &str, before: CacheSnapshot) -> (u64, u64, u64) {
    let lowers = omega::bind_plan::BIND_AND_LOWER_CALLS
        .get()
        .saturating_sub(before.lowers);
    let (hits, renders) = cache_finish_pair(label, before);
    (hits, lowers, renders)
}

fn cache_finish_pair(label: &str, before: CacheSnapshot) -> (u64, u64) {
    #[cfg(all(feature = "metal", feature = "instrument", target_os = "macos"))]
    if label == "metal" {
        return cache_finish_stage();
    }
    #[cfg(feature = "wgpu-backend")]
    if label == "wgpu" {
        return cache_finish_portable(&before);
    }
    #[cfg(feature = "cuda-driver")]
    if label == "cuda"
        && let Some(driver) = &before.driver
    {
        return cache_finish_native(driver, &before);
    }
    let _ = (label, &before);
    (0, 0)
}

#[cfg(all(feature = "metal", feature = "instrument", target_os = "macos"))]
fn cache_finish_stage() -> (u64, u64) {
    let after = omega::metal::metal_stage_totals();
    (after.pipeline_hits, after.emit_calls)
}

#[cfg(feature = "wgpu-backend")]
fn cache_finish_portable(before: &CacheSnapshot) -> (u64, u64) {
    let hits = omega::wgpu_driver::PIPELINE_HITS
        .get()
        .saturating_sub(before.hits);
    let renders = omega::wgpu_driver::PIPELINE_MISSES
        .get()
        .saturating_sub(before.misses);
    (hits, renders)
}

#[cfg(feature = "cuda-driver")]
fn cache_finish_native(driver: &omega::CudaDriver, before: &CacheSnapshot) -> (u64, u64) {
    let hits = driver.disk_cache_hits().saturating_sub(before.disk_hits);
    let renders = driver
        .kernel_compilations()
        .saturating_sub(before.compilations);
    (hits, renders)
}

fn c19_errors(label: &str) -> Result<Vec<String>, Outcome> {
    with_elementwise_cell(|program, symbols, roots, _named| {
        let empty: [(&str, QuantizedBlock<'_>); 0] = [];
        let (engine, driver) = target_for(label);
        let error = c19_refusal(engine, driver, program, symbols, &empty, roots)?;
        if !matches!(error, BackendError::Tensor(_)) {
            return Err(refused("refusal was not a typed tensor error"));
        }
        Ok(Vec::new())
    })
}

fn c19_refusal(
    engine: Engine,
    driver: Option<GpuDriver>,
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'_>)],
    roots: &[NodeId],
) -> Result<BackendError, Outcome> {
    let policy = target_policy();
    match plan_named(engine, driver, program, symbols, named, roots, policy) {
        Err(error) => Ok(error),
        Ok(mut plan) => match execute_plan_named(&mut plan, named) {
            Err(error) => Ok(error),
            Ok(_) => Err(refused("unresolved blocks ran")),
        },
    }
}

#[cfg(feature = "train")]
const IN_DIM: usize = 3;
#[cfg(feature = "train")]
const HIDDEN_DIM: usize = 4;
#[cfg(feature = "train")]
const OUT_DIM: usize = 2;
#[cfg(feature = "train")]
const PARAMETERS: [&str; 4] = ["w1", "b1", "w2", "b2"];

gated_cell!(train c20_training_step, training_cells, "training step needs train");

#[cfg(feature = "train")]
fn training_cells(label: &str) -> Result<Vec<String>, Outcome> {
    let element = proxima_numeric::NumericFormat::default()
        .to_dtype()
        .ok_or_else(|| refused("default format names no dtype"))?;
    let mut program = Vec::new();
    let loss = training_forward(&mut program, element)?;
    training_run_program(&program, loss, label)?;
    Ok(Vec::new())
}

#[cfg(feature = "train")]
fn training_state() -> (Vec<(String, Vec<ConstantLiteral>)>, Vec<ConstantLiteral>) {
    let mut state: Vec<(String, Vec<ConstantLiteral>)> = Vec::new();
    let mut lcg = Lcg(7);
    let x_values: Vec<ConstantLiteral> = (0..IN_DIM).map(|_| lcg.next_unit()).collect();
    state.push(("x".to_owned(), x_values.clone()));
    state.push(("y".to_owned(), vec![1.0, 0.0]));
    state.push(("step".to_owned(), vec![1.0]));
    for parameter in PARAMETERS {
        let count = match parameter {
            "w1" => IN_DIM * HIDDEN_DIM,
            "b1" => HIDDEN_DIM,
            "w2" => HIDDEN_DIM * OUT_DIM,
            _ => OUT_DIM,
        };
        state.push((
            parameter.to_owned(),
            (0..count).map(|_| lcg.next_unit()).collect(),
        ));
        state.push((adam_first_moment_name(parameter), vec![0.0; count]));
        state.push((adam_second_moment_name(parameter), vec![0.0; count]));
    }
    (state, x_values)
}

#[cfg(feature = "train")]
fn training_run_program(program: &[Op], loss: NodeId, label: &str) -> Result<(), Outcome> {
    let cpu_config = training_config("cpu");
    let target_config = training_config(label);
    let cpu_built =
        build_optimizer_step(program, loss, &PARAMETERS, &cpu_config).map_err(from_display)?;
    let target_built =
        build_optimizer_step(program, loss, &PARAMETERS, &target_config).map_err(from_display)?;
    let (state, x_values) = training_state();
    let named = support::as_named_blocks(&state);
    let mut cpu = cpu_built.plan(&named).map_err(from_display)?;
    let mut target = target_built.plan(&named).map_err(from_display)?;
    for step_number in [1.0, 2.0, 3.0] {
        training_check_step(&mut cpu, &mut target, &x_values, step_number)?;
    }
    Ok(())
}

#[cfg(feature = "train")]
fn training_check_step(
    cpu: &mut TrainingStep,
    target: &mut TrainingStep,
    x_values: &[ConstantLiteral],
    step_number: ConstantLiteral,
) -> Result<(), Outcome> {
    let batch: Vec<(String, Vec<_>)> = vec![
        ("x".to_owned(), x_values.to_vec()),
        ("y".to_owned(), vec![1.0, 0.0]),
        ("step".to_owned(), vec![step_number]),
    ];
    let named_batch = support::as_named_blocks(&batch);
    let cpu_loss = cpu.step(&named_batch).map_err(from_display)?;
    let target_loss = target.step(&named_batch).map_err(from_display)?;
    if (cpu_loss - target_loss).abs() >= 1e-4 {
        return Err(refused("training loss differs from cpu oracle"));
    }
    if ((cpu_loss + 0.5) - target_loss).abs() < 1e-4 {
        return Err(refused("altered training loss matched"));
    }
    compare_training_state(cpu, target)
}

#[cfg(feature = "train")]
fn training_config(label: &str) -> TrainConfig {
    TrainConfig::builder()
        .runtime(label_config(label))
        .adam(AdamConfig {
            learning_rate: 0.05,
            ..AdamConfig::default()
        })
        .build()
        .expect("the training config validates")
}

#[cfg(feature = "train")]
fn compare_training_state(oracle: &TrainingStep, actual: &TrainingStep) -> Result<(), Outcome> {
    for (name, values) in oracle.state() {
        let got = actual
            .state_value(name)
            .ok_or_else(|| refused("device state missing"))?;
        if got.len() != values.len() {
            return Err(refused("training state length differs"));
        }
        for (want, value) in values.iter().zip(got) {
            if (want - value).abs() >= 1e-4 {
                return Err(refused("training state differs from cpu oracle"));
            }
            if ((want + 0.5) - value).abs() < 1e-4 {
                return Err(refused("altered training state matched"));
            }
        }
    }
    Ok(())
}

#[cfg(feature = "train")]
fn training_forward(program: &mut Vec<Op>, element: DType) -> Result<NodeId, Outcome> {
    let input = input_leaf(program, element, vec![Extent::Static(IN_DIM as u32)], "x");
    let target = input_leaf(program, element, vec![Extent::Static(OUT_DIM as u32)], "y");
    let (first_weight, first_bias, second_weight, second_bias) = training_weights(program, element);
    let hidden_pre = training_dense(program, element, input, first_weight, first_bias)?;
    let hidden = relu(program, element, hidden_pre, 1);
    let output_pre = training_dense(program, element, hidden, second_weight, second_bias)?;
    Ok(softmax_cross_entropy(
        program, element, output_pre, target, 1, 0,
    ))
}

#[cfg(feature = "train")]
fn training_weights(program: &mut Vec<Op>, element: DType) -> (NodeId, NodeId, NodeId, NodeId) {
    let shapes = [
        (
            "w1",
            vec![
                Extent::Static(IN_DIM as u32),
                Extent::Static(HIDDEN_DIM as u32),
            ],
        ),
        ("b1", vec![Extent::Static(HIDDEN_DIM as u32)]),
        (
            "w2",
            vec![
                Extent::Static(HIDDEN_DIM as u32),
                Extent::Static(OUT_DIM as u32),
            ],
        ),
        ("b2", vec![Extent::Static(OUT_DIM as u32)]),
    ];
    let nodes: Vec<NodeId> = shapes
        .into_iter()
        .map(|(name, shape)| input_leaf(program, element, shape, name))
        .collect();
    (nodes[0], nodes[1], nodes[2], nodes[3])
}

#[cfg(feature = "train")]
fn training_dense_sum(
    program: &mut Vec<Op>,
    element: DType,
    input: NodeId,
    weight: NodeId,
) -> Result<NodeId, Outcome> {
    let product = elementwise(
        program,
        element,
        ScalarOp::Multiply,
        &[(weight, "ab->ab"), (input, "a->ab")],
    )
    .map_err(from_display)?;
    reduce(
        program,
        element,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        "ab->ab",
        "b->ab",
    )
    .map_err(from_display)
}

#[cfg(feature = "train")]
fn training_dense(
    program: &mut Vec<Op>,
    element: DType,
    input: NodeId,
    weight: NodeId,
    bias: NodeId,
) -> Result<NodeId, Outcome> {
    let sum = training_dense_sum(program, element, input, weight)?;
    elementwise(
        program,
        element,
        ScalarOp::Add,
        &[(sum, "a->a"), (bias, "a->a")],
    )
    .map_err(from_display)
}

gated_cell!(coreml c21_coreml, c21_edge_cells, "coreml edge needs coreml-lane");

#[cfg(all(feature = "coreml-lane", target_os = "macos"))]
fn c21_edge_cells() -> Result<Vec<String>, Outcome> {
    let package = mlp_mil_package()?;
    let directory = tempfile::tempdir().map_err(from_display)?;
    let compiler =
        omega::coreml::compile::Compiler::locate(directory.path()).map_err(from_display)?;
    let first = compiler.compile(&package).map_err(from_display)?;
    let second = compiler.compile(&package).map_err(from_display)?;
    check_compile_cache(&first, &second)?;
    let model_mil = first.model_mil().map_err(from_display)?;
    check_operator_counts(&model_mil)?;
    let output = mlp_output("cpu")?;
    cpu_mlp_cell(&output)
}

#[cfg(all(feature = "coreml-lane", target_os = "macos"))]
fn mlp_mil_package() -> Result<proxima_mil::writer::MilPackage, Outcome> {
    let bytes = mlp::two_layer_mlp_bytes();
    let model = parse_complete(&bytes).map_err(from_display)?;
    let graph = model
        .graph
        .as_ref()
        .ok_or_else(|| refused("mlp bytes carry no graph"))?;
    let lowered = lower_graph(graph).map_err(from_display)?;
    let shapes = infer(&lowered.program, &[]).map_err(from_display)?;
    proxima_mil::writer::write_lowered(&lowered, &shapes, &[]).map_err(from_display)
}

#[cfg(all(feature = "coreml-lane", target_os = "macos"))]
fn check_compile_cache(
    first: &omega::coreml::compile::Compiled,
    second: &omega::coreml::compile::Compiled,
) -> Result<(), Outcome> {
    if first.cache_hit || !second.cache_hit || first.sha256 != second.sha256 {
        return Err(refused(
            "core ml compile cache did not hit on second compile",
        ));
    }
    Ok(())
}

#[cfg(all(feature = "coreml-lane", target_os = "macos"))]
fn check_operator_counts(model_mil: &str) -> Result<(), Outcome> {
    let counts = omega::coreml::compile::operator_counts(model_mil);
    let matmul = counts.get("matmul").copied().unwrap_or(0);
    let altered_expected = 3;
    if matmul != 2 || matmul == altered_expected {
        return Err(refused("compiled mil matmul count is not 2"));
    }
    Ok(())
}

gated_cell!(mlx c22_mlx, mlx_cells, "mlx edge needs mlx-gdn");

#[cfg(proxima_mlx)]
fn mlx_cells() -> Result<Vec<String>, Outcome> {
    if !omega::mlx::AVAILABLE || !omega::mlx::linked() || omega::mlx::PREFIX.is_empty() {
        return Err(refused("mlx native bridge is not linked"));
    }
    Ok(Vec::new())
}

fn c23_plan_introspection(label: &str) -> Result<Vec<String>, Outcome> {
    with_elementwise_cell(|program, symbols, roots, named| {
        let (oracle, mut plan) = planned(label, program, symbols, &named, roots)?;
        let evaluated = execute_plan_named(&mut plan, &named).map_err(from_backend)?;
        check_agreement(&oracle, &evaluated)?;
        introspect_plan(&plan, symbols)?;
        Ok(Vec::new())
    })
}

fn introspect_plan(plan: &Plan, symbols: &[u64]) -> Result<(), Outcome> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if let Plan::Metal(handle) = plan {
        if handle.bound_symbols() != symbols {
            return Err(refused("plan bound symbols differ from request"));
        }
        if handle.arena_peak_bytes().is_none() || handle.arena_slot_count().is_none() {
            return Err(refused("plan arena built no census"));
        }
        let _ = (handle.dispatch_type(), handle.math_mode());
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    let _ = (plan, symbols);
    Ok(())
}

gated_cell!(
    replay c24_dispatch_replay,
    replay_capture_cells,
    "dispatch replay needs metal and instrument"
);

#[cfg(all(feature = "metal", feature = "instrument", target_os = "macos"))]
fn replay_capture_cells() -> Result<Vec<String>, Outcome> {
    with_elementwise_cell(|program, symbols, roots, named| {
        let (oracle, mut plan) = planned("metal", program, symbols, &named, roots)?;
        let _ = omega::take_captured_dispatches();
        let evaluated = temp_env::with_vars(
            [
                ("PROXIMA_CAPTURE_NODES", Some("all")),
                ("PROXIMA_CAPTURE_LIVE", Some("1")),
                ("PROXIMA_CAPTURE_STEPS", None),
            ],
            || execute_plan_named(&mut plan, &named),
        )
        .map_err(from_backend)?;
        check_agreement(&oracle, &evaluated)?;
        let dispatches = omega::take_captured_dispatches();
        replay_first_dispatch(&dispatches, roots.first().copied(), &evaluated)
    })
}

#[cfg(all(feature = "metal", feature = "instrument", target_os = "macos"))]
fn replay_first_dispatch(
    dispatches: &[omega::CapturedDispatch],
    root: Option<NodeId>,
    evaluated: &Evaluated,
) -> Result<Vec<String>, Outcome> {
    let absent_root = || refused("program names no root");
    let absent_dispatch = || refused("root dispatch was not captured");
    let absent_output = || refused("root output missing");
    let node = root.ok_or_else(absent_root)?;
    let dispatch = dispatches
        .iter()
        .find(|item| item.node == node.0)
        .ok_or_else(absent_dispatch)?;
    let replayed = dispatch
        .replay_output_elements(None)
        .map_err(from_display)?;
    let (values, _) = evaluated.get(node).ok_or_else(absent_output)?;
    let expected: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    check_replay(&expected, &replayed)?;
    Ok(Vec::new())
}

#[cfg(all(feature = "metal", feature = "instrument", target_os = "macos"))]
fn check_replay(expected: &[u8], replayed: &[u8]) -> Result<(), Outcome> {
    let mut altered = expected.to_vec();
    if let Some(first) = altered.first_mut() {
        *first = first.wrapping_add(1);
    }
    if replayed != expected || replayed == altered.as_slice() {
        return Err(refused("replayed dispatch differs from plan output"));
    }
    Ok(())
}

fn assert_every_row_has_targets() {
    for capability in omega::capability::CAPABILITIES {
        assert!(
            !capability.targets.is_empty(),
            "capability {} lists no targets",
            capability.id
        );
    }
}

fn open_cells_output() -> Option<File> {
    let value = std::env::var("OMEGA_CELLS_OUT").ok()?;
    let path = if Path::new(&value).is_absolute() {
        PathBuf::from(&value)
    } else {
        Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/..")).join(&value)
    };
    Some(File::create(&path).expect("cells output file is creatable"))
}

fn adapter_found() -> bool {
    #[cfg(feature = "wgpu-backend")]
    {
        omega::probe_wgpu().is_ok()
    }
    #[cfg(not(feature = "wgpu-backend"))]
    {
        false
    }
}

fn run_all_cells() -> (Tally, Vec<String>) {
    let mut tally = Tally::default();
    let mut lines = Vec::new();
    for (row, label, listed_only) in omega::capability::cells() {
        if listed_only {
            tally.hip_listed += 1;
            continue;
        }
        let mut cell = run(row, label);
        match cell.outcome {
            Outcome::Passed => tally.add_passed(row, label),
            Outcome::NoDevice => tally.nodevice += 1,
            Outcome::Refused(shape) => {
                tally.failed += 1;
                cell.lines.push(format!("refused {row}:{label} {shape}"));
            }
        }
        lines.extend(cell.lines);
    }
    (tally, lines)
}

fn emit_line(sink: &mut Option<File>, line: &str) {
    if let Some(file) = sink {
        writeln!(file, "{line}").expect("cells output file is writable");
    }
    println!("{line}");
}

fn summary_line(tally: &Tally) -> String {
    let host = if cfg!(target_os = "macos") {
        "mac"
    } else {
        "versailles"
    };
    format!(
        "capabilities=24  cells host={host} cpu={} metal={} cuda={} wgpu={} coreml={} mlx={} hip-listed={} nodevice={} passed={} failed={}",
        tally.cpu,
        tally.metal,
        tally.cuda,
        tally.wgpu,
        tally.coreml,
        tally.mlx,
        tally.hip_listed,
        tally.nodevice,
        tally.passed,
        tally.failed
    )
}

fn expected_summary(wgpu_found: bool) -> &'static str {
    if cfg!(target_os = "macos") {
        if wgpu_found {
            "capabilities=24  cells host=mac cpu=5 metal=20 cuda=0 wgpu=8 coreml=1 mlx=1 hip-listed=0 nodevice=0 passed=35 failed=0"
        } else {
            "capabilities=24  cells host=mac cpu=5 metal=20 cuda=0 wgpu=0 coreml=1 mlx=1 hip-listed=0 nodevice=8 passed=21 failed=0"
        }
    } else if wgpu_found {
        "capabilities=24  cells host=versailles cpu=5 metal=0 cuda=16 wgpu=8 coreml=0 mlx=0 hip-listed=3 nodevice=0 passed=29 failed=0"
    } else {
        "capabilities=24  cells host=versailles cpu=5 metal=0 cuda=16 wgpu=0 coreml=0 mlx=0 hip-listed=3 nodevice=8 passed=21 failed=0"
    }
}

fn write_report(
    sink: &mut Option<File>,
    tally: &Tally,
    cell_lines: &[String],
    wgpu_found: bool,
) -> String {
    if cfg!(feature = "wgpu-backend") {
        let status = if wgpu_found { "found" } else { "none" };
        emit_line(sink, &format!("wgpu-adapter={status}"));
    }
    for (index, capability) in omega::capability::CAPABILITIES.iter().enumerate() {
        emit_line(
            sink,
            &format!("row {} cells={}", capability.id, tally.row_counts[index]),
        );
    }
    let identities: Vec<&String> = cell_lines
        .iter()
        .filter(|line| line.starts_with("identity "))
        .collect();
    for line in &identities {
        emit_line(sink, line);
    }
    emit_line(sink, &format!("identities={}", identities.len()));
    for line in cell_lines
        .iter()
        .filter(|line| line.starts_with("cache-hit "))
    {
        emit_line(sink, line);
    }
    for line in cell_lines
        .iter()
        .filter(|line| line.starts_with("refused "))
    {
        emit_line(sink, line);
    }
    let summary = summary_line(tally);
    emit_line(sink, &summary);
    summary
}

#[test]
fn cells() {
    assert_every_row_has_targets();
    let mut sink = open_cells_output();
    let wgpu_found = adapter_found();
    let (tally, cell_lines) = run_all_cells();
    let final_line = write_report(&mut sink, &tally, &cell_lines, wgpu_found);
    let expected = expected_summary(wgpu_found);
    assert_eq!(
        final_line, expected,
        "summary line {final_line} differs from host expectation {expected}"
    );
}
