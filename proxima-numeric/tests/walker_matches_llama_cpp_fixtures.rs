#![allow(clippy::expect_used)]
//! The one block walker against llama.cpp's own `dequantize_row_*` output, for every fixture in
//! `tests/fixtures/llama_dequant/` (see its README): blocks llama.cpp quantized from a real
//! weight, and one expected bit pattern per element. No format is named here: each manifest row's
//! type name is matched, case-insensitively, against `NumericFormat::name`.

use std::fs;
use std::path::PathBuf;

use proxima_numeric::{NumericFormat, decode_blocks};

const ROWS: usize = 27;

struct Row {
    name: String,
    elements: usize,
}

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/llama_dequant")
}

fn manifest() -> Vec<Row> {
    let text = fs::read_to_string(fixtures().join("manifest.tsv")).expect("the manifest exists");
    text.lines()
        .skip(1)
        .map(|line| {
            let columns: Vec<&str> = line.split('\t').collect();
            Row {
                name: columns[0].to_string(),
                elements: columns[2].parse().expect("elements is a count"),
            }
        })
        .collect()
}

fn expected_bits(row: &Row) -> Vec<u32> {
    let text = fs::read_to_string(fixtures().join(format!("{}.expected.txt", row.name)))
        .expect("the expected bits exist");
    text.lines()
        .map(|line| u32::from_str_radix(line.trim(), 16).expect("a hexadecimal bit pattern"))
        .collect()
}

fn format_named(name: &str) -> NumericFormat {
    NumericFormat::from_name(&name.to_lowercase())
        .unwrap_or_else(|| panic!("no format is named {name}"))
}

#[test]
fn the_walker_reproduces_llama_cpp_for_every_fixture() {
    let rows = manifest();
    let mut compared = 0;
    let mut differing = 0;
    let mut report = Vec::new();
    for row in &rows {
        let format = format_named(&row.name);
        let bytes =
            fs::read(fixtures().join(format!("{}.bin", row.name))).expect("the blocks exist");
        let expected = expected_bits(row);
        assert_eq!(
            expected.len(),
            row.elements,
            "{}: expected element count",
            row.name
        );
        let mut walked = vec![0.0; row.elements];
        decode_blocks(&format, &bytes, &mut walked)
            .unwrap_or_else(|error| panic!("{}: the walker refused: {error:?}", row.name));
        let wrong: Vec<usize> = (0..row.elements)
            .filter(|index| walked[*index].to_bits() != expected[*index])
            .collect();
        if let Some(first) = wrong.first() {
            report.push(format!(
                "{}: {} differ, first {first}: got {:08x} expected {:08x}",
                row.name,
                wrong.len(),
                walked[*first].to_bits(),
                expected[*first]
            ));
        }
        eprintln!(
            "{}: {} elements, {} differ",
            row.name,
            row.elements,
            wrong.len()
        );
        differing += wrong.len();
        compared += 1;
    }
    assert_eq!(report, Vec::<String>::new());
    assert_eq!(compared, ROWS);
    assert_eq!(differing, 0);
}
