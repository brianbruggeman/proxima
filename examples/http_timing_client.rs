//! Times full request/response round trips against any HTTP server using
//! proxima's own `Client` (`Client::builder().http(url).tcp()`, as in
//! `examples/sugar_composition.rs`).
//!
//! Run: `cargo run --example http_timing_client --features "http1-native,macros" --
//! <base-url> <path> <json-body-file> <runs>`
//!
//! One warm-up request is sent and discarded, then `runs` requests are timed
//! each from send to the fully collected body. Each run prints one line with
//! the token counts found in the response body; a summary line carries mean
//! and p50 in milliseconds. Counts are read, never inferred: an OpenAI
//! `usage` object (`prompt_tokens`, `completion_tokens`) or llama-server's
//! `tokens_evaluated` / `tokens_predicted`; absent fields print as `none`.

use std::time::{Duration, Instant};

use proxima::ProximaError;
use proxima::prelude::*;
use serde_json::Value;

struct TokenCounts {
    prompt: Option<u64>,
    completion: Option<u64>,
}

fn counts_from_body(body: &[u8]) -> TokenCounts {
    let value: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    let pick = |paths: &[&[&str]]| {
        paths
            .iter()
            .find_map(|path| path.iter().try_fold(&value, |node, key| node.get(key)).and_then(Value::as_u64))
    };
    TokenCounts {
        prompt: pick(&[&["usage", "prompt_tokens"], &["tokens_evaluated"]]),
        completion: pick(&[&["usage", "completion_tokens"], &["tokens_predicted"]]),
    }
}

fn show(count: Option<u64>) -> String {
    count.map_or_else(|| "none".to_owned(), |number| number.to_string())
}

fn millis(elapsed: Duration) -> String {
    let micros = elapsed.as_micros();
    format!("{}.{:03}", micros / 1000, micros % 1000)
}

async fn one_round_trip(client: &Client, path: &str, body: &[u8]) -> Result<(Duration, TokenCounts), ProximaError> {
    let started = Instant::now();
    let response = client
        .call("POST", path)
        .header("content-type", "application/json")
        .body(body.to_vec())
        .send()
        .await?;
    let status = response.status();
    let payload = response.bytes().await?;
    let elapsed = started.elapsed();
    if status != 200 {
        return Err(ProximaError::Decode(format!("status {status}: {}", String::from_utf8_lossy(&payload))));
    }
    Ok((elapsed, counts_from_body(&payload)))
}

struct Job {
    base: String,
    path: String,
    body: Vec<u8>,
    runs: u32,
}

fn parse_args() -> Result<Job, ProximaError> {
    let mut args = std::env::args().skip(1);
    let usage = || ProximaError::Config("usage: http_timing_client <base-url> <path> <json-body-file> <runs>".to_owned());
    let base = args.next().ok_or_else(usage)?;
    let path = args.next().ok_or_else(usage)?;
    let body_file = args.next().ok_or_else(usage)?;
    let runs: u32 = args.next().ok_or_else(usage)?.parse().map_err(|_| usage())?;
    if runs == 0 {
        return Err(usage());
    }
    let body = std::fs::read(&body_file).map_err(|error| ProximaError::Config(format!("{body_file}: {error}")))?;
    Ok(Job { base, path, body, runs })
}

#[proxima::main]
async fn main() -> Result<(), ProximaError> {
    let Job { base, path, body, runs } = parse_args()?;
    let client = Client::builder().http(base).tcp().build()?;
    one_round_trip(&client, &path, &body).await?;
    let mut timings = Vec::new();
    for run in 1..=runs {
        let (elapsed, counts) = one_round_trip(&client, &path, &body).await?;
        println!("run={run} ms={} prompt_tokens={} completion_tokens={}", millis(elapsed), show(counts.prompt), show(counts.completion));
        timings.push(elapsed);
    }
    timings.sort();
    let mean = timings.iter().sum::<Duration>() / runs;
    println!("summary runs={runs} mean_ms={} p50_ms={}", millis(mean), millis(timings[timings.len() / 2]));
    Ok(())
}
