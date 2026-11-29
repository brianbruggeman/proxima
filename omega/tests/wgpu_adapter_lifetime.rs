//! one dense Elementwise-Identity program planned and executed repeatedly on the wgpu driver in one process: the vulkan loader's ICD dlopen takes static TLS that is never returned, so a per-plan `wgpu::Instance` stopped finding an adapter around the 27th plan
#![cfg(all(feature = "cpu", feature = "wgpu-backend"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use omega::backend::{Engine, GpuDriver, execute_plan_named, plan_named};
use proxima_numeric::{DType, NumericFormat, NumericPolicy};
use proxima_tensor::{Extent, IndexMap, Op, QuantizedBlock, ScalarOp, append, map};

const ITERATIONS: usize = 40;
const ELEMENTS: u32 = 16;

fn identity_program(dtype: DType) -> Vec<Op> {
    let mut program = Vec::new();
    let input = append(
        &mut program,
        Op::Input {
            dtype,
            shape: vec![Extent::Static(ELEMENTS)],
            name: Some("x".into()),
        },
    );
    append(
        &mut program,
        Op::Elementwise {
            dtype,
            body: ScalarOp::Identity,
            operands: vec![(input, IndexMap::Affine(map::projection(1, &[0])))],
            name: None,
        },
    );
    program
}

#[test]
fn forty_wgpu_plans_in_one_process_each_plan_execute_and_match_their_input() {
    let NumericFormat::Scalar(host_layout) = NumericFormat::host_element() else {
        panic!("the host element is a scalar layout");
    };
    let program = identity_program(DType::Layout(host_layout));
    let data: Vec<_> = (0..ELEMENTS).map(|value| value as _).collect();
    let named = vec![("x", QuantizedBlock::from(data.as_slice()))];
    let mut failures = Vec::new();
    for iteration in 0..ITERATIONS {
        let outcome = plan_named(Engine::Gpu, Some(GpuDriver::Wgpu), &program, &[], &named, &[], NumericPolicy::default())
            .map_err(|error| format!("plan: {error}"))
            .and_then(|mut plan| {
                let evaluated = execute_plan_named(&mut plan, &named).map_err(|error| format!("execute: {error}"))?;
                let exact = evaluated.root().len() == data.len()
                    && evaluated.root().iter().zip(&data).all(|(got, want)| got.to_bits() == want.to_bits());
                if exact { Ok(()) } else { Err("output differs from input".to_string()) }
            });
        if let Err(reason) = outcome {
            failures.push((iteration, reason));
        }
    }
    assert!(
        failures.is_empty(),
        "first failing iteration {} of {ITERATIONS}: {} ({} failed)",
        failures[0].0,
        failures[0].1,
        failures.len()
    );
}
