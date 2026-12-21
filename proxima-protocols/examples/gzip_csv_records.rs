//! Read a gzipped CSV catalog through `GzipDecoder` and
//! `CsvRecordCodec`, printing one summary line.

use std::env::args;
use std::fs::read;
use std::process::ExitCode;

use bytes::{Buf, BytesMut};
use proxima_codec::FrameCodec;
use proxima_primitives::pipe::sans_io::drive_to_completion;
use proxima_protocols::csv::{CsvError, CsvRecordCodec, last_record};
use proxima_protocols::gzip::GzipDecoder;

const CHUNK_BYTES: usize = 64 * 1024;

fn main() -> ExitCode {
    let Some(path) = args().nth(1) else {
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
    let compressed = read(path).map_err(|error| format!("read {path}: {error}"))?;
    let bytes_in = compressed.len();
    let codec = CsvRecordCodec::default();
    let (bytes_out, records, window, csv_error) = decode(&codec, &compressed)?;
    if let Some(error) = csv_error {
        return Err(format!("csv: {error}"));
    }
    let records = count_tail(&codec, &window, records)?;
    Ok(format!(
        "bytes_in={bytes_in} bytes_out={bytes_out} records={records}"
    ))
}

type Decoded = (usize, usize, BytesMut, Option<CsvError>);

fn decode(codec: &CsvRecordCodec, compressed: &[u8]) -> Result<Decoded, String> {
    let mut decoder = GzipDecoder::new();
    let mut window = BytesMut::new();
    let mut csv_error = None;
    let mut records = 0_usize;
    let mut bytes_out = 0_usize;
    drive_to_completion(&mut decoder, compressed.chunks(CHUNK_BYTES), |chunk| {
        consume_chunk(
            codec,
            chunk,
            &mut window,
            &mut records,
            &mut bytes_out,
            &mut csv_error,
        );
    })
    .map_err(|error| format!("gzip: {error}"))?;
    Ok((bytes_out, records, window, csv_error))
}

fn consume_chunk(
    codec: &CsvRecordCodec,
    chunk: &[u8],
    window: &mut BytesMut,
    records: &mut usize,
    bytes_out: &mut usize,
    csv_error: &mut Option<CsvError>,
) {
    *bytes_out += chunk.len();
    if csv_error.is_some() {
        return;
    }
    window.extend_from_slice(chunk);
    advance_records(codec, window, records, csv_error);
}

fn advance_records(
    codec: &CsvRecordCodec,
    window: &mut BytesMut,
    records: &mut usize,
    csv_error: &mut Option<CsvError>,
) {
    loop {
        match codec.parse_frame(window) {
            Ok((_record, consumed)) => {
                *records += 1;
                window.advance(consumed);
            }
            Err(CsvError::Incomplete) => break,
            Err(error) => {
                *csv_error = Some(error);
                break;
            }
        }
    }
}

fn count_tail(codec: &CsvRecordCodec, window: &[u8], records: usize) -> Result<usize, String> {
    match last_record(window, codec.delimiter()) {
        Ok(Some(_record)) => Ok(records + 1),
        Ok(None) => Ok(records),
        Err(error) => Err(format!("csv tail: {error}")),
    }
}
