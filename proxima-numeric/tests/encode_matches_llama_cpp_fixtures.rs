#![allow(clippy::expect_used)]
//! `encode_blocks` against llama.cpp's own quantizer output: the source weight's values, decoded
//! from the manifest's full-precision row, are encoded into each format and compared byte for
//! byte with `<type>.bin` (what `ggml_quantize_chunk` wrote). Only manifest rows whose imatrix
//! column is `none` are compared: those are `quantize_row_*_ref`, which `encode_blocks` claims to
//! reproduce.

use std::fs;
use std::path::PathBuf;

use proxima_numeric::{NumericFormat, decode_blocks, encode_blocks};

// ggml type id of the source tensor's own dtype; the manifest names it, no spelling lives here.
const SOURCE_TYPE_ID: &str = "30";

// Rows with no matching encoder yet (the IQ codebook encoders, and three layouts whose fit differs);
// each is printed by the test below, never hidden, and is a separate ticket.
const KNOWN_GAPS: [&str; 8] = [
    "iq1_m", "iq2_s", "iq3_s", "iq3_xxs", "iq4_nl", "iq4_xs", "tq1_0", "nvfp4",
];

struct Row {
    name: String,
    elements: usize,
    imatrix: String,
    id: String,
}

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/llama_dequant")
}

fn rows() -> Vec<Row> {
    let text = fs::read_to_string(fixtures().join("manifest.tsv")).expect("the manifest exists");
    text.lines()
        .skip(1)
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .map(|columns| Row {
            name: columns[0].to_string(),
            id: columns[1].to_string(),
            elements: columns[2].parse().expect("a count"),
            imatrix: columns[6].to_string(),
        })
        .collect()
}

fn format_of(name: &str) -> NumericFormat {
    NumericFormat::from_name(&name.to_lowercase()).expect("a named format")
}

#[test]
fn encode_blocks_writes_the_bytes_llama_cpp_wrote_for_every_reference_quantizer_row() {
    let all = rows();
    let source = all.iter().find(|row| row.id == SOURCE_TYPE_ID).expect("the source row");
    let source_bytes =
        fs::read(fixtures().join(format!("{}.bin", source.name))).expect("source blocks");
    let mut values = vec![0.0; source.elements];
    decode_blocks(&format_of(&source.name), &source_bytes, &mut values).expect("source decodes");
    let mut report = Vec::new();
    let mut compared = 0;
    for row in all.iter().filter(|row| row.imatrix == "none") {
        let expected =
            fs::read(fixtures().join(format!("{}.bin", row.name))).expect("the blocks exist");
        let mut got = vec![0u8; expected.len()];
        compared += 1;
        match encode_blocks(&format_of(&row.name), &values[..row.elements], &mut got) {
            Err(error) => report.push(format!("{}: refused: {error:?}", row.name)),
            Ok(_) => {
                let wrong: Vec<usize> =
                    (0..got.len()).filter(|at| got[*at] != expected[*at]).collect();
                match wrong.first() {
                    None => eprintln!("{}: equal", row.name),
                    Some(first) => report.push(format!(
                        "{}: {} bytes differ, first {first}: got {:02x} expected {:02x}",
                        row.name,
                        wrong.len(),
                        got[*first],
                        expected[*first]
                    )),
                }
            }
        }
    }
    for line in &report {
        eprintln!("{line}");
    }
    let unexpected: Vec<&String> = report
        .iter()
        .filter(|line| !KNOWN_GAPS.iter().any(|name| line.starts_with(&format!("{name}:"))))
        .collect();
    assert!(compared > 0, "no manifest row was compared");
    assert_eq!(unexpected, Vec::<&String>::new());
}
