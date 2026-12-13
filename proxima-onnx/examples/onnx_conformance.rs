//! Runs every ONNX backend node test under one directory on the CPU
//! reference and prints the outcomes:
//!
//! ```sh
//! cargo run -p proxima-onnx --example onnx_conformance -- <node-dir>
//! ```
//!
//! One `<test> <outcome>` line per test directory, then
//! `total=<N> pass=<p> fail=<f> unsupported=<u> error=<e>`. Exits nonzero
//! when `N` is 0. Built from [`run_suite`] from `tests/support/conformance.rs`.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

#[path = "../tests/support/conformance.rs"]
mod conformance;

use conformance::{report, run_suite};

fn main() -> ExitCode {
    let Some(root) = env::args_os().nth(1).map(PathBuf::from) else {
        eprintln!("usage: onnx_conformance <node-dir>");
        return ExitCode::from(2);
    };
    let results = match run_suite(&root) {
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
