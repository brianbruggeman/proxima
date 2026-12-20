//! Read a gzipped CSV catalog through `GzipDecoder` and
//! `CsvRecordCodec`, printing one summary line.

use std::process::ExitCode;

use bytes::{Buf, BytesMut};
use proxima_codec::FrameCodec;
use proxima_primitives::pipe::sans_io::drive_to_completion;
use proxima_protocols::csv::{CsvError, CsvRecordCodec, last_record};
use proxima_protocols::gzip::GzipDecoder;

const CHUNK_BYTES: usize = 64 * 1024;

fn main() -> ExitCode {
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("usage: gzip_csv_records <path>");
        return ExitCode::from(1);
    };
    match run(&path) {
        Ok(line) => {
            println!("{line}");
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("{message}");
            ExitCode::from(1)
        }
    }
}

fn run(path: &str) -> Result<String, String> {
    let compressed = std::fs::read(path).map_err(|error| format!("read {path}: {error}"))?;
    let bytes_in = compressed.len();
    let codec = CsvRecordCodec::default();
    let mut decoder = GzipDecoder::new();
    let mut window = BytesMut::new();
    let mut csv_error = None;
    let mut records = 0_usize;
    let mut bytes_out = 0_usize;

    drive_to_completion(&mut decoder, compressed.chunks(CHUNK_BYTES), |chunk| {
        bytes_out += chunk.len();
        window.extend_from_slice(chunk);
        if csv_error.is_some() {
            return;
        }
        loop {
            match codec.parse_frame(&window) {
                Ok((_record, consumed)) => {
                    records += 1;
                    window.advance(consumed);
                }
                Err(CsvError::Incomplete) => break,
                Err(error) => {
                    csv_error = Some(error);
                    break;
                }
            }
        }
    })
    .map_err(|error| format!("gzip: {error}"))?;

    if let Some(error) = csv_error {
        return Err(format!("csv: {error}"));
    }
    match last_record(&window) {
        Ok(Some(_record)) => records += 1,
        Ok(None) => {}
        Err(error) => return Err(format!("csv tail: {error}")),
    }
    Ok(format!(
        "bytes_in={bytes_in} bytes_out={bytes_out} records={records}"
    ))
}
