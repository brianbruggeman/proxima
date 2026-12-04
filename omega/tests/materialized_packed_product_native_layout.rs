//! PROXNUM-775 fix1: an `Elementwise` over a packed leaf that a consumer reads
//! through a materialized buffer addresses the leaf at its native packed layout.
//!
//! The weight is `ssm_out`-sized (`Q4_K`, GGUF `[out = 1024, in = 2048]` row-major) and
//! declared contraction-first, `[in, out]`, as every matmul projection declares it. The
//! `view` over it and the contraction over `view` are both requested, so the `view` is a
//! materialized product of the packed leaf rather than a fused read. At T >= 2 the declared
//! row-major strides read `k * 1024 + n` where the bytes hold `n * 2048 + k`.
//!
//! Each cell compares the `view` and the contraction, on Metal, on WGSL (wgpu) and on the CPU, against a
//! dequantize-then-dot reference computed here, independent of both backends.

#![cfg(any(
    all(feature = "metal", feature = "instrument", target_os = "macos"),
    feature = "wgpu-backend"
))]

use omega::Codec;
use omega::backend::{Engine, GpuDriver, execute_plan_named, plan_named};
use proxima_gguf::quant::q4_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
use proxima_numeric::compare::rms_rel;
use proxima_numeric::{DType, NumericFormat, NumericPolicy, PackedRows};
use proxima_tensor::test_support::Lcg;
use proxima_tensor::{
    Extent, IndexMap, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp, append,
    projection,
};

const IN_DIM: usize = QK_K * 8;
const OUT_DIM: usize = 1024;

macro_rules! rows {
    ($values:expr) => {
        PackedRows::from_values(&NumericFormat::host_element(), &$values)
            .map_err(|why| format!("host rows: {why:?}"))?
    };
}

macro_rules! decoded {
    ($rows:expr) => {{
        let mut out = Vec::new();
        $rows
            .decode_all(&mut out)
            .map_err(|why| format!("host rows decode: {why:?}"))?;
        out
    }};
}

fn host_dtype(format: &NumericFormat) -> Option<DType> {
    match format {
        NumericFormat::Scalar(layout) => Some(DType::Layout(*layout)),
        _ => None,
    }
}

fn quantized_codec(elements: usize, bytes: usize) -> Option<Codec> {
    Codec::every().find(|format| {
        usize::from(format.elements_per_block()) == elements
            && usize::from(format.bytes_per_block()) == bytes
    })
}

fn leaf(program: &mut Vec<Op>, dtype: DType, dims: &[usize], name: &str) -> NodeId {
    append(
        program,
        Op::Input {
            dtype,
            shape: dims.iter().map(|dim| Extent::Static(*dim as u32)).collect(),
            name: Some(name.to_string()),
        },
    )
}

struct Cell {
    program: Vec<Op>,
    view: NodeId,
    sum: NodeId,
}

fn cell(dtype: DType, tokens: usize) -> Cell {
    let mut program = Vec::new();
    let weight = leaf(&mut program, dtype, &[IN_DIM, OUT_DIM], "weight");
    let activation = leaf(&mut program, dtype, &[tokens, IN_DIM], "activation");
    let view = append(
        &mut program,
        Op::Elementwise {
            dtype,
            body: ScalarOp::Identity,
            operands: vec![(weight, IndexMap::Affine(projection(2, &[0, 1])))],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype,
            body: ScalarOp::Multiply,
            operands: vec![
                (view, IndexMap::Affine(projection(3, &[1, 2]))),
                (activation, IndexMap::Affine(projection(3, &[0, 1]))),
            ],
            name: None,
        },
    );
    let sum = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(projection(3, &[0, 2])),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    Cell { program, view, sum }
}

fn random_rows(seed: u64, count: usize) -> Result<PackedRows, String> {
    let mut lcg = Lcg(seed);
    let values: Vec<_> = (0..count).map(|_| lcg.next_unit()).collect();
    Ok(rows!(values))
}

fn relative_l2(actual: &PackedRows, reference: &PackedRows) -> Result<String, String> {
    let error = rms_rel(actual, reference).map_err(|why| format!("rms_rel: {why:?}"))?;
    Ok(format!("{:e}", decoded!(error)[0]))
}

fn run(tokens: usize, driver: GpuDriver) -> Result<(), String> {
    let dtype =
        host_dtype(&NumericFormat::host_element()).ok_or("the host element is a scalar layout")?;
    let codec = quantized_codec(QK_K, BLOCK_BYTES)
        .ok_or("a described format holds the quantizer's block")?;
    let row_bytes = IN_DIM / QK_K * BLOCK_BYTES;
    let mut packed = vec![0_u8; OUT_DIM * row_bytes];
    let mut weights = Vec::new();
    for (row, out) in packed.chunks_exact_mut(row_bytes).enumerate() {
        let values = decoded!(random_rows(7_000 + row as u64, IN_DIM)?);
        quantize(&values, out).map_err(|why| format!("quantize: {why:?}"))?;
        let mut dequantized = vec![0.0; IN_DIM];
        dequantize(out, &mut dequantized).map_err(|why| format!("dequantize: {why:?}"))?;
        weights.push(dequantized);
    }
    let activation = decoded!(random_rows(97 + tokens as u64, tokens * IN_DIM)?);

    let mut view_reference = vec![0.0; IN_DIM * OUT_DIM];
    for (out, row) in weights.iter().enumerate() {
        for (depth, value) in row.iter().enumerate() {
            view_reference[depth * OUT_DIM + out] = *value;
        }
    }
    let mut sum_reference = Vec::new();
    for values in activation.as_chunks::<IN_DIM>().0 {
        for row in &weights {
            let dot = row
                .iter()
                .zip(values)
                .fold(libm::fabs(0.0), |sum, (weight, value)| {
                    libm::fma((*weight).into(), (*value).into(), sum)
                });
            sum_reference.push(dot as _);
        }
    }

    let cell = cell(dtype, tokens);
    let named = [
        (
            "weight",
            QuantizedBlock::Packed {
                codec,
                bytes: &packed,
            },
        ),
        ("activation", QuantizedBlock::from(activation.as_slice())),
    ];
    let outputs = [cell.view, cell.sum];
    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &cell.program,
        &[],
        &named,
        &outputs,
        NumericPolicy::bit_exact(),
    )
    .map_err(|why| format!("cpu plan: {why:?}"))?;
    let cpu =
        execute_plan_named(&mut cpu_plan, &named).map_err(|why| format!("cpu run: {why:?}"))?;
    let mut gpu_plan = plan_named(
        Engine::Gpu,
        Some(driver),
        &cell.program,
        &[],
        &named,
        &outputs,
        NumericPolicy::default(),
    )
    .map_err(|why| format!("{driver:?} plan: {why:?}"))?;
    let gpu = execute_plan_named(&mut gpu_plan, &named)
        .map_err(|why| format!("{driver:?} run: {why:?}"))?;
    let gpu_label = format!("{driver:?}");

    let mut failures = Vec::new();
    for (label, node, reference) in [
        ("view", cell.view, &view_reference),
        ("sum", cell.sum, &sum_reference),
    ] {
        for (backend, evaluated) in [("cpu", &cpu), (gpu_label.as_str(), &gpu)] {
            let (values, _) = evaluated
                .get(node)
                .ok_or_else(|| format!("{backend} returned no {label}"))?;
            if values.len() != reference.len() {
                failures.push(format!("{backend} {label}: length {}", values.len()));
                continue;
            }
            let error = relative_l2(&rows!(values), &rows!(reference))?;
            std::println!("T={tokens} {backend} {label} rel_l2={error}");
            if error.parse().unwrap_or(1.0) >= 1e-5 {
                failures.push(format!("{backend} {label}: rel_l2={error}"));
            }
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(format!("T={tokens}: {}", failures.join("; ")))
    }
}

#[cfg(all(feature = "metal", feature = "instrument", target_os = "macos"))]
#[proxima::test]
#[case::t1(1)]
#[case::t2(2)]
#[case::t3(3)]
#[case::t4(4)]
async fn a_materialized_packed_product_matches_the_dequantized_reference_on_metal_and_cpu(
    #[case] tokens: usize,
) {
    assert_eq!(run(tokens, GpuDriver::Metal), Ok(()));
}

#[cfg(feature = "wgpu-backend")]
#[proxima::test]
#[case::t1(1)]
#[case::t2(2)]
#[case::t3(3)]
#[case::t4(4)]
async fn a_materialized_packed_product_matches_the_dequantized_reference_on_wgsl_and_cpu(
    #[case] tokens: usize,
) {
    assert_eq!(run(tokens, GpuDriver::Wgpu), Ok(()));
}
