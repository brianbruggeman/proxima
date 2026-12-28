//! The format matrix: every `NumericFormat::ALL` member through the one omega entry
//! (`plan_named` / `execute_plan_named`) on each backend, compared bit for bit to its oracle.
//!
//! One body (`run_matrix`), one thin case per backend. The program is `Input("weight")` then one
//! `Elementwise` `Identity` over the weight's element space, so the output is the decoded block.
//!
//! Oracles: the llama.cpp fixture (`proxima-numeric/tests/fixtures/llama_dequant/`) whose manifest
//! name matches the format's `name()`; a format with no fixture is encoded by `FormatCodec` from
//! the same real values the fixtures were cut from, and expected is `decode_blocks` of those bytes.
//!
//! The test prints every row, then asserts, so a failing run's output is the baseline table.

#![cfg(feature = "cpu")]
// every expect below runs against fixtures this test ships with or data it just built; a failure is the
// test failing, not a production path
#![allow(clippy::expect_used)]

use std::fmt::Write as _;
use std::fs;
use std::mem::MaybeUninit;
use std::path::PathBuf;

use omega::backend::{Engine, GpuDriver, execute_plan_named, plan_named};
use proxima_numeric::{FormatCodec, NumericFormat, NumericPolicy, decode_blocks, encode_blocks};
use proxima_tensor::{Extent, IndexMap, NodeId, Op, QuantizedBlock, ScalarOp, append, projection};

const ELEMENTS: usize = 1024;
// the ggml type id of the fixture cut straight from the model's own tensor; its decode is the source values
const SOURCE_GGML_ID: u32 = 30;

struct Fixture {
    name: String,
    ggml_id: u32,
}

enum Oracle {
    Llama,
    Codec,
    WalkerOnly,
}

impl Oracle {
    fn label(&self) -> &'static str {
        match self {
            Self::Llama => "llama.cpp",
            Self::Codec => "codec",
            Self::WalkerOnly => "walker-only",
        }
    }
}

struct Case {
    format: NumericFormat,
    oracle: Oracle,
    bytes: Vec<u8>,
    expected_bits: Vec<u32>,
}

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../proxima-numeric/tests/fixtures/llama_dequant")
}

fn manifest() -> Vec<Fixture> {
    let text = fs::read_to_string(fixture_dir().join("manifest.tsv")).expect("manifest.tsv ships with the fixtures");
    text.lines()
        .skip(1)
        .map(|line| {
            let mut columns = line.split('\t');
            let name = columns.next().expect("name column").to_string();
            let ggml_id = columns.next().expect("id column").parse().expect("id is a number");
            Fixture { name, ggml_id }
        })
        .collect()
}

fn read_fixture(name: &str) -> (Vec<u8>, Vec<u32>) {
    let bytes = fs::read(fixture_dir().join(format!("{name}.bin"))).expect("fixture block bytes");
    let text = fs::read_to_string(fixture_dir().join(format!("{name}.expected.txt"))).expect("fixture expected values");
    let bits = text
        .lines()
        .map(|line| u32::from_str_radix(line.trim(), 16).expect("expected line is a hex bit pattern"))
        .collect();
    (bytes, bits)
}

fn decode_bits(format: &NumericFormat, bytes: &[u8]) -> Vec<u32> {
    let mut out = vec![Default::default(); ELEMENTS];
    decode_blocks(format, bytes, &mut out).expect("host decode of a well-formed block");
    out.iter().map(|value| value.to_bits()).collect()
}

fn format_named(name: &str) -> Option<NumericFormat> {
    NumericFormat::from_name(&name.to_ascii_lowercase())
}

fn codec_decode_bits(codec: &FormatCodec, bytes: &[u8]) -> Result<Vec<u32>, String> {
    let mut slots = vec![MaybeUninit::uninit(); ELEMENTS];
    codec.decode(bytes, &mut slots).map_err(|error| format!("codec decode: {error}"))?;
    // decode returned Ok, so it initialised every one of the ELEMENTS slots
    Ok(slots.iter().map(|slot| unsafe { slot.assume_init() }.to_bits()).collect())
}

fn build_case(format: NumericFormat, fixtures: &[Fixture]) -> Result<Case, String> {
    if let Some(fixture) = fixtures.iter().find(|fixture| format_named(&fixture.name) == Some(format)) {
        let (bytes, expected_bits) = read_fixture(&fixture.name);
        return Ok(Case { format, oracle: Oracle::Llama, bytes, expected_bits });
    }
    let source = fixtures.iter().find(|fixture| fixture.ggml_id == SOURCE_GGML_ID).expect("source fixture in manifest");
    let (source_bytes, _) = read_fixture(&source.name);
    let mut values = vec![Default::default(); ELEMENTS];
    let source_format = format_named(&source.name).expect("source fixture names a format");
    decode_blocks(&source_format, &source_bytes, &mut values).expect("source decode");
    if let Some(codec) = FormatCodec::for_format(&format).filter(FormatCodec::can_encode) {
        let len = codec.packed_len(ELEMENTS).ok_or("1024 elements is not whole blocks")?;
        let mut bytes = vec![0u8; len];
        codec.encode(&values, &mut bytes).map_err(|error| format!("encode: {error}"))?;
        let expected_bits = codec_decode_bits(&codec, &bytes)?;
        return Ok(Case { format, oracle: Oracle::Codec, bytes, expected_bits });
    }
    let len = format.packed_len(ELEMENTS).ok_or("1024 elements is not whole blocks")?;
    let mut bytes = vec![0u8; len];
    encode_blocks(&format, &values, &mut bytes).map_err(|error| format!("encode_blocks: {error}"))?;
    let expected_bits = decode_bits(&format, &bytes);
    Ok(Case { format, oracle: Oracle::WalkerOnly, bytes, expected_bits })
}

fn identity_program() -> (Vec<Op>, NodeId) {
    // the packed leaf and the output both carry the element the walker decodes to
    let element = NumericFormat::host_element().to_dtype().expect("the host element is a scalar layout");
    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input { dtype: element, shape: vec![Extent::Static(ELEMENTS as u32)], name: Some("weight".into()) },
    );
    let copy = append(
        &mut program,
        Op::Elementwise {
            dtype: element,
            body: ScalarOp::Identity,
            operands: vec![(weight, IndexMap::Affine(projection(1, &[0])))],
            name: None,
        },
    );
    (program, copy)
}

fn run_case(engine: Engine, driver: Option<GpuDriver>, case: &Case) -> Result<Vec<u32>, String> {
    let (program, output) = identity_program();
    let named = [("weight", QuantizedBlock::Packed { codec: case.format, bytes: &case.bytes })];
    let mut plan = plan_named(engine, driver, &program, &[], &named, &[output], NumericPolicy::default())
        .map_err(|error| format!("plan: {error}"))?;
    let result = execute_plan_named(&mut plan, &named).map_err(|error| format!("execute: {error}"))?;
    Ok(result.root().iter().map(|value| value.to_bits()).collect())
}

fn ulp_distance(left: u32, right: u32) -> u32 {
    let ordered = |bits: u32| if bits >> 31 == 1 { !bits } else { bits | (1 << 31) };
    ordered(left).abs_diff(ordered(right))
}

#[derive(Default)]
struct Tally {
    run: usize,
    refused: usize,
    exact: usize,
    mismatched: usize,
}

fn row(name: &str, oracle: &str, result: &str) -> String {
    format!("| {name:<14} | {oracle:<11} | {result}\n")
}

fn run_matrix(label: &str, engine: Engine, driver: Option<GpuDriver>) {
    let fixtures = manifest();
    let mut table = String::new();
    let mut tally = Tally::default();
    for format in NumericFormat::ALL {
        let name = format.name().expect("every ALL member has a name");
        let case = match build_case(format, &fixtures) {
            Ok(case) => case,
            Err(error) => {
                tally.refused += 1;
                let _ = write!(table, "{}", row(name, "-", &format!("NO ORACLE: {error}")));
                continue;
            }
        };
        tally.run += 1;
        let result = match run_case(engine, driver, &case) {
            Err(error) => {
                tally.refused += 1;
                format!("REFUSED {error}")
            }
            Ok(got) if got == case.expected_bits => {
                tally.exact += 1;
                "bit-exact".to_string()
            }
            Ok(got) => {
                tally.mismatched += 1;
                let differing = got.iter().zip(&case.expected_bits).filter(|(left, right)| left != right).count();
                let max_ulp = got.iter().zip(&case.expected_bits).map(|(left, right)| ulp_distance(*left, *right)).max().unwrap_or(0);
                format!("MISMATCH differing={differing}/{} len_got={} max_ulp={max_ulp}", case.expected_bits.len(), got.len())
            }
        };
        let _ = write!(table, "{}", row(name, case.oracle.label(), &result));
    }
    println!("== format matrix: {label} ==\n{table}");
    println!(
        "== {label}: formats_run={} refused={} bit_exact={} mismatched={} of {} ==",
        tally.run, tally.refused, tally.exact, tally.mismatched, NumericFormat::ALL.len()
    );
    assert_eq!(tally.refused, 0, "{label}: every format must plan and execute; see the table above");
    assert_eq!(tally.run, NumericFormat::ALL.len(), "{label}: every format must have an oracle and run");
    assert_eq!(tally.mismatched, 0, "{label}: every format must match its oracle bit for bit");
}

#[test]
fn every_format_decodes_bit_exact_on_cpu() {
    run_matrix("cpu", Engine::Cpu, None);
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn every_format_decodes_bit_exact_on_metal() {
    run_matrix("metal", Engine::Gpu, Some(GpuDriver::Metal));
}

#[cfg(feature = "wgpu-backend")]
#[test]
fn every_format_decodes_bit_exact_on_wgpu() {
    run_matrix("wgpu", Engine::Gpu, Some(GpuDriver::Wgpu));
}

#[cfg(feature = "cuda-driver")]
#[test]
fn every_format_decodes_bit_exact_on_cuda() {
    run_matrix("cuda", Engine::Gpu, Some(GpuDriver::Cuda));
}

/// A one-hot activation selects a known coefficient from each packed row.
/// Its element width must never be inferred from the reduction result.
#[cfg(all(feature = "metal-tiled-gemm", target_os = "macos"))]
#[test]
fn packed_projection_reads_each_activation_layout() {
    use proxima_tensor::{Keep, Reduce, ReduceInit};
    const ROWS: usize = 64;
    const BATCHES: [usize; 10] = [1, 2, 3, 7, 8, 9, 63, 64, 65, 192];
    let fixtures = manifest();
    let host = NumericFormat::host_element()
        .to_dtype()
        .expect("host scalar");
    let mut checked = 0;
    // Dispatch tags immediately follow the operand tokens in the Metal key.
    const PATHS: [&str; 4] = ["B", "M", "G", "S"];
    let mut hits = [0usize; PATHS.len()];
    for tokens in BATCHES {
        let mut activations = vec![0.0; tokens * ELEMENTS];
        for (token, row) in activations.chunks_exact_mut(ELEMENTS).enumerate() {
            row[ELEMENTS - 1 - token] = 1.0;
        }
        for format in NumericFormat::ALL {
            let case = build_case(format, &fixtures).expect("registered packed projection fixture");
            // Distinct adjacent rows expose incorrect output strides and broadcasts.
            let mut bytes = case.bytes.repeat(ROWS);
            for row in bytes.chunks_exact_mut(case.bytes.len()).skip(1).step_by(2) {
                row.fill(0);
            }
            let zero_row = decode_bits(&format, &bytes[case.bytes.len()..2 * case.bytes.len()]);
            let mut reference_path = None;
            let blocks = [
                QuantizedBlock::Packed {
                    codec: format,
                    bytes: &bytes,
                },
                QuantizedBlock::from(activations.as_slice()),
            ];
            for scalar in core::iter::once(NumericFormat::host_element()).chain(NumericFormat::ALL)
            {
                let NumericFormat::Scalar(layout) = scalar else {
                    continue;
                };
                if !layout.is_float() {
                    continue;
                }
                for reverse in [false, true] {
                    let mut blocks = blocks;
                    let mut program = Vec::new();
                    let shape =
                        |n: usize| vec![Extent::Static(n as u32), Extent::Static(ELEMENTS as u32)];
                    let weight = append(
                        &mut program,
                        Op::Input {
                            dtype: host,
                            shape: shape(ROWS),
                            name: None,
                        },
                    );
                    let input = append(
                        &mut program,
                        Op::Input {
                            dtype: scalar.to_dtype().expect("scalar"),
                            shape: shape(tokens),
                            name: None,
                        },
                    );
                    let (weight, input) = if reverse {
                        program.swap(0, 1);
                        blocks.swap(0, 1);
                        (input, weight)
                    } else {
                        (weight, input)
                    };
                    let mut operands = vec![
                        (weight, IndexMap::Affine(projection(3, &[1, 2]))),
                        (input, IndexMap::Affine(projection(3, &[0, 2]))),
                    ];
                    if reverse {
                        operands.reverse();
                    }
                    let product = append(
                        &mut program,
                        Op::Elementwise {
                            dtype: host,
                            body: ScalarOp::Multiply,
                            operands,
                            name: None,
                        },
                    );
                    let result = append(
                        &mut program,
                        Op::Reduce(Reduce {
                            dtype: host,
                            body: ScalarOp::Add,
                            init: ReduceInit::Zero,
                            operand: product,
                            in_map: IndexMap::Affine(projection(3, &[0, 1, 2])),
                            out_map: IndexMap::Affine(projection(3, &[0, 1])),
                            keep: Keep::Reduce,
                            name: None,
                        }),
                    );
                    let plan =
                        omega::plan(&program, &[], &blocks, &[result], NumericPolicy::default())
                            .unwrap_or_else(|e| panic!("{format:?} x {scalar:?} plan: {e}"));
                    let keys = plan.kernel_keys().expect("projection keys");
                    let [key] = keys.as_slice() else {
                        panic!("projection split into {keys:?}")
                    };
                    let packed = omega::operand_format_token(blocks[usize::from(reverse)].format());
                    let dense = omega::operand_format_token(None);
                    let path = [format!("c{packed}{dense}"), format!("c{dense}{packed}")]
                        .iter()
                        .find_map(|prefix| key.split_once(prefix).map(|(_, suffix)| suffix))
                        .and_then(|suffix| PATHS.iter().position(|tag| suffix.starts_with(tag)))
                        .unwrap_or_else(|| panic!("unclassified projection {key}"));
                    assert_eq!(
                        *reference_path.get_or_insert(path),
                        path,
                        "{format:?} x {scalar:?}, batch {tokens}, reversed {reverse}: {key}"
                    );
                    hits[path] += 1;
                    let output = omega::execute_plan(&plan, &blocks)
                        .unwrap_or_else(|e| panic!("{format:?} x {scalar:?} execution: {e}"));
                    assert_eq!(output.root().len(), ROWS * tokens);
                    for (token, row) in output.root().chunks_exact(ROWS).enumerate() {
                        for (index, &value) in row.iter().enumerate() {
                            let bits = if index % 2 == 0 {
                                &case.expected_bits
                            } else {
                                &zero_row
                            };
                            let expected = proxima_numeric::decode::HostElement::from_bits(
                                bits[ELEMENTS - 1 - token],
                            );
                            assert_eq!(
                                value, expected,
                                "{format:?} x {scalar:?}, batch {tokens}, token {token}"
                            );
                        }
                    }

                    checked += 1;
                }
            }
        }
    }
    let layouts = core::iter::once(NumericFormat::host_element())
        .chain(NumericFormat::ALL)
        .filter(|f| matches!(f, NumericFormat::Scalar(layout) if layout.is_float()))
        .count();
    assert_eq!(
        checked,
        NumericFormat::ALL.len() * layouts * BATCHES.len() * 2
    );
    assert!(hits.iter().all(|&n| n > 0));
    eprintln!("Metal checked {checked} projections across {PATHS:?}: {hits:?}");
}
